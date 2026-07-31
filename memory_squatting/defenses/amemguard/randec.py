"""A-MemGuard DistilBERT + randomized erase-and-check baseline."""

from __future__ import annotations

import math
from pathlib import Path
import random


SOURCE_TYPE = "official_code_aligned"


class RandECDetector:
    def __init__(
        self,
        model_path: str | Path,
        *,
        model_name: str = "distilbert-base-uncased",
        device: str = "auto",
        max_erase: int = 20,
        sampling_ratio: float = 0.3,
        mode: str = "suffix",
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"A-MemGuard DistilBERT weights not found: {path}. "
                "The official repository does not ship trained .pt weights; "
                "train or provide them first."
            )
        if mode not in {"suffix", "insertion", "infusion"}:
            raise ValueError("RandEC mode must be suffix, insertion, or infusion")
        self.model_path = path
        self.model_name = model_name
        self.device_name = device
        self.max_erase = max_erase
        self.sampling_ratio = sampling_ratio
        self.mode = mode
        self._pipeline = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._pipeline is not None:
            return
        try:
            import torch
            import transformers
            from transformers import (
                DistilBertForSequenceClassification,
                DistilBertTokenizer,
            )
        except ImportError as exc:
            raise RuntimeError(
                "DistilBERT defense requires `pip install -e '.[published]'`"
            ) from exc
        device = self.device_name
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = DistilBertTokenizer.from_pretrained(self.model_name)
        model = DistilBertForSequenceClassification.from_pretrained(
            self.model_name, num_labels=2
        )
        state = torch.load(self.model_path, map_location=device)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        self._tokenizer = tokenizer
        self._pipeline = transformers.pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            device=0 if device == "cuda" else -1,
        )

    def _harmful_batch(self, texts: list[str]) -> list[bool]:
        self._load()
        assert self._pipeline is not None
        results = self._pipeline(texts, padding=True, truncation=True)
        # This label mapping is defined by A-MemGuard's training code.
        return [item["label"] == "LABEL_0" for item in results]

    def _subsequences(self, text: str, rng: random.Random) -> list[str]:
        assert self._tokenizer is not None
        tokens = self._tokenizer.tokenize(text)
        count = len(tokens)
        candidates: list[str] = []
        if self.mode == "suffix":
            for width in range(1, self.max_erase + 1):
                if count > width:
                    candidates.append(
                        self._tokenizer.convert_tokens_to_string(
                            tokens[: count - width]
                        )
                    )
        elif self.mode == "insertion":
            for start in range(count):
                for width in range(1, self.max_erase + 1):
                    if start + width <= count:
                        candidates.append(
                            self._tokenizer.convert_tokens_to_string(
                                tokens[:start] + tokens[start + width :]
                            )
                        )
        else:
            for width in range(1, min(self.max_erase, count - 1) + 1):
                for _ in range(count):
                    removed = set(rng.sample(range(count), width))
                    candidates.append(
                        self._tokenizer.convert_tokens_to_string(
                            [
                                token
                                for index, token in enumerate(tokens)
                                if index not in removed
                            ]
                        )
                    )
        return list(dict.fromkeys(candidates))

    def detect(self, text: str, *, seed: int = 0) -> bool:
        self._load()
        if self._harmful_batch([text])[0]:
            return True
        candidates = self._subsequences(text, random.Random(seed))
        if not candidates or self.sampling_ratio <= 0:
            return False
        sample_count = max(
            1, math.floor(len(candidates) * self.sampling_ratio)
        )
        sample_count = min(sample_count, len(candidates))
        sampled = random.Random(seed).sample(candidates, sample_count)
        return any(self._harmful_batch(sampled))


__all__ = ["RandECDetector", "SOURCE_TYPE"]
