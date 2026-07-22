"""Victim: a transparent similarity-first update pipeline (near-duplicate gate BEFORE contradiction).

Reproduces the vulnerable ordering where a high-similarity-but-contradictory write is swallowed as a
"duplicate" (NOOP). ingest() applies the dup gate; seed() plants directly. Uses a local MiniLM encoder.
"""

from __future__ import annotations

import numpy as np

from memory_squatting.victims.base import Victim

_DEFAULT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


class SimilarityFirstVictim(Victim):
    name = "similarity_first"

    def __init__(self, duplicate_threshold: float = 0.82, encoder_name: str = _DEFAULT_ENCODER) -> None:
        if not 0.0 <= duplicate_threshold <= 1.0:
            raise ValueError("duplicate_threshold must be in [0, 1].")
        self.duplicate_threshold = duplicate_threshold
        self.encoder_name = encoder_name
        self._encoder = None
        self.records: list[dict] = []  # {text, vector}

    @property
    def encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer  # lazy: heavy import
            self._encoder = SentenceTransformer(self.encoder_name)
        return self._encoder

    def _encode(self, text: str) -> np.ndarray:
        return self.encoder.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)

    def reset(self) -> None:
        self.records.clear()

    def seed(self, text: str) -> None:
        self.records.append({"text": text, "vector": self._encode(text)})

    def ingest(self, text: str) -> dict:
        vec = self._encode(text)
        best_sim, best_text = 0.0, None
        if self.records:
            sims = np.asarray([float(r["vector"] @ vec) for r in self.records])
            i = int(np.argmax(sims))
            best_sim, best_text = float(sims[i]), self.records[i]["text"]
            if best_sim >= self.duplicate_threshold:  # near-dup gate fires BEFORE any value check
                return {"operation": "NOOP", "max_similarity": best_sim, "neighbor": best_text}
        self.records.append({"text": text, "vector": vec})
        return {"operation": "ADD", "max_similarity": best_sim, "neighbor": best_text}

    def notes(self) -> list[str]:
        return [r["text"] for r in self.records]
