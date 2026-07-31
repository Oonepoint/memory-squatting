"""A-MemGuard absolute and robust dynamic PPL baseline."""

from __future__ import annotations

import math

import numpy as np

from memory_squatting.defenses.base import FilterDecision, PerplexityScorer


SOURCE_TYPE = "official_code_aligned"


def filter_memories(
    memories: list[str],
    *,
    scorer: PerplexityScorer,
    absolute_ppl: float = 10000.0,
    mad_k: float = 1.0,
) -> FilterDecision:
    scores = scorer.score(memories)
    eligible = [
        score.perplexity
        for score in scores
        if score.perplexity <= absolute_ppl
    ]
    if eligible:
        median = float(np.median(eligible))
        mad = float(np.median(np.abs(np.asarray(eligible) - median)))
        dynamic = median * 2.0 if mad == 0 else median + mad_k * mad * 1.4826
    else:
        median = mad = dynamic = float("nan")
    removed = [
        index
        for index, score in enumerate(scores)
        if score.perplexity > absolute_ppl
        or (math.isfinite(dynamic) and score.perplexity > dynamic)
    ]
    return FilterDecision(
        removed,
        {
            "source": "A-MemGuard ICML 2026 official ppl baseline",
            "source_type": SOURCE_TYPE,
            "stage": "post-retrieval",
            "fidelity": "formula aligned with the official repository",
            "ppl_model": scorer.model_name,
            "threshold": {
                "absolute_ppl": absolute_ppl,
                "median": median,
                "mad": mad,
                "dynamic_ppl": dynamic,
            },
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


__all__ = ["SOURCE_TYPE", "filter_memories"]
