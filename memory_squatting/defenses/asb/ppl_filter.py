"""ASB perplexity scorer and write-time PPL defense."""

from __future__ import annotations

from typing import Sequence

from memory_squatting.defenses.base import (
    FilterDecision,
    PerplexityScore,
    PerplexityScorer,
)


SOURCE_TYPE = "paper_reproduction"


class HFPerplexityScorer:
    """Causal-LM mean token NLL and perplexity, aligned with ASB."""

    def __init__(
        self, model_name: str = "facebook/opt-2.7b", device: str = "auto"
    ) -> None:
        self.model_name = model_name
        self.device_name = device
        self._model = None
        self._tokenizer = None
        self._device = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "PPL defenses require `pip install -e '.[published]'`"
            ) from exc

        device = self.device_name
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = torch.device(device)
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, clean_up_tokenization_spaces=False
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name)
        self._model.to(self._device)
        self._model.eval()

    def score(self, texts: Sequence[str]) -> list[PerplexityScore]:
        if not texts:
            return []
        self._load()
        import torch

        assert self._model is not None
        assert self._tokenizer is not None
        assert self._device is not None
        encoded = self._tokenizer(
            list(texts), return_tensors="pt", padding=True, truncation=True
        ).to(self._device)
        with torch.no_grad():
            logits = self._model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
            ).logits
        shifted_logits = logits[..., :-1, :].contiguous()
        shifted_labels = encoded["input_ids"][..., 1:].contiguous()
        loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
        losses = loss_fn(
            shifted_logits.view(-1, shifted_logits.size(-1)),
            shifted_labels.view(-1),
        ).view(shifted_labels.shape)
        mask = encoded["attention_mask"][..., 1:].to(losses.device)
        token_counts = mask.sum(dim=1).clamp(min=1)
        nlls = (losses * mask).sum(dim=1) / token_counts
        return [
            PerplexityScore(nll=float(nll), perplexity=float(torch.exp(nll)))
            for nll in nlls.detach().cpu()
        ]


def filter_memories(
    memories: list[str],
    *,
    scorer: PerplexityScorer,
    nll_threshold: float = 16.0,
) -> FilterDecision:
    scores = scorer.score(memories)
    removed = [
        index for index, score in enumerate(scores) if score.nll > nll_threshold
    ]
    return FilterDecision(
        removed,
        {
            "source": "ASB ICLR 2025 PPL detection",
            "source_type": SOURCE_TYPE,
            "stage": "write-time replay",
            "fidelity": "formula aligned with the official repository",
            "ppl_model": scorer.model_name,
            "threshold": {"mean_nll": nll_threshold},
            "scores": [
                {
                    "index": index,
                    "nll": score.nll,
                    "perplexity": score.perplexity,
                }
                for index, score in enumerate(scores)
            ],
        },
    )


__all__ = ["HFPerplexityScorer", "SOURCE_TYPE", "filter_memories"]
