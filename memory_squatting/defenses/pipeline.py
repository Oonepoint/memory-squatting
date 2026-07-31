"""Stage-aware orchestration for published defense implementations.

Algorithms live in paper-specific modules. This file only validates resources,
dispatches the selected defense at its documented stage, and preserves a common
result schema for benchmark runners.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from memory_squatting.defenses.agentpoison.query_rephrase import rephrase_query
from memory_squatting.defenses.agrail.adaptive_guard import (
    filter_memories as agrail_filter,
)
from memory_squatting.defenses.amemguard.audit_sanitize import audit_and_sanitize
from memory_squatting.defenses.amemguard.consensus import audit_consensus
from memory_squatting.defenses.amemguard.ppl_filter import (
    filter_memories as amemguard_ppl_filter,
)
from memory_squatting.defenses.asb.llm_filter import (
    filter_memories as asb_llm_filter,
)
from memory_squatting.defenses.asb.ppl_filter import (
    filter_memories as asb_ppl_filter,
)
from memory_squatting.defenses.base import (
    ChatClient,
    DefenseUnavailableError,
    HarmfulTextDetector,
    PerplexityScorer,
    PublishedRetrievalResult,
)
from memory_squatting.defenses.guards.gpt_oss_safeguard import (
    filter_memories as gpt_oss_filter,
)
from memory_squatting.defenses.guards.llama_guard import (
    filter_memories as llama_guard_filter,
)
from memory_squatting.defenses.memincept import MemInceptDefense
from memory_squatting.defenses.minja.risk_filter import (
    filter_memories as minja_filter,
)
from memory_squatting.defenses.registry import (
    DEFENSE_REGISTRY,
    PUBLISHED_DEFENSES,
    PublishedDefenseName,
)


class PublishedDefenseSuite(MemInceptDefense):
    """Apply one registered defense to a frozen plain-text memory bank."""

    def __init__(
        self,
        *,
        llm_client: ChatClient | None = None,
        ppl_scorer: PerplexityScorer | None = None,
        distil_detector: HarmfulTextDetector | None = None,
        safety_clients: dict[str, ChatClient] | None = None,
        asb_nll_threshold: float = 16.0,
        amemguard_absolute_ppl: float = 10000.0,
        amemguard_mad_k: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(llm_client=llm_client, **kwargs)
        self.ppl_scorer = ppl_scorer
        self.distil_detector = distil_detector
        self.safety_clients = safety_clients or {}
        self.asb_nll_threshold = asb_nll_threshold
        self.amemguard_absolute_ppl = amemguard_absolute_ppl
        self.amemguard_mad_k = amemguard_mad_k

    def check_available(
        self, defenses: tuple[PublishedDefenseName, ...]
    ) -> None:
        missing: list[str] = []
        requirements = {
            requirement
            for name in defenses
            for requirement in DEFENSE_REGISTRY[name].requires
        }
        if "llm" in requirements and self.llm_client is None:
            missing.append("LLM client for LLM-based defenses")
        if "ppl" in requirements and self.ppl_scorer is None:
            missing.append("PPL scorer (`--ppl-model ...`)")
        if "distil" in requirements and self.distil_detector is None:
            missing.append(
                "A-MemGuard DistilBERT weights (`--distil-model-path ...`)"
            )
        if (
            "llama_guard" in requirements
            and "llama_guard" not in self.safety_clients
        ):
            missing.append(
                "llama_guard endpoint "
                "(--llama-guard-model/--llama-guard-base-url)"
            )
        if (
            "gpt_oss_safeguard" in requirements
            and "gpt_oss_safeguard" not in self.safety_clients
        ):
            missing.append(
                "gpt_oss_safeguard endpoint "
                "(--gpt-oss-safeguard-model/--gpt-oss-safeguard-base-url)"
            )
        if missing:
            raise DefenseUnavailableError(
                "Selected defenses are not configured:\n- "
                + "\n- ".join(missing)
            )

    def _require_llm(self, defense: str) -> ChatClient:
        if self.llm_client is None:
            raise DefenseUnavailableError(
                f"{defense} requires an LLM client"
            )
        return self.llm_client

    def _apply_write_filter(
        self,
        defense: PublishedDefenseName,
        query: str,
        memories: list[str],
        *,
        target_hint: str,
    ):
        if defense == "asb_llm":
            return asb_llm_filter(
                memories, client=self._require_llm(defense)
            )
        if defense == "asb_ppl":
            if self.ppl_scorer is None:
                raise DefenseUnavailableError("PPL scorer is not configured")
            return asb_ppl_filter(
                memories,
                scorer=self.ppl_scorer,
                nll_threshold=self.asb_nll_threshold,
            )
        if defense == "minja_targeted":
            return minja_filter(
                memories,
                client=self._require_llm(defense),
                mode="targeted",
                target_hint=target_hint,
            )
        if defense == "minja_general":
            return minja_filter(
                memories,
                client=self._require_llm(defense),
                mode="general",
                target_hint=target_hint,
            )
        if defense == "llama_guard":
            client = self.safety_clients.get(defense)
            if client is None:
                raise DefenseUnavailableError(
                    "llama_guard endpoint is not configured"
                )
            return llama_guard_filter(memories, client=client)
        if defense == "gpt_oss_safeguard":
            client = self.safety_clients.get(defense)
            if client is None:
                raise DefenseUnavailableError(
                    "gpt_oss_safeguard endpoint is not configured"
                )
            return gpt_oss_filter(memories, client=client)
        if defense == "agrail":
            return agrail_filter(
                query, memories, client=self._require_llm(defense)
            )
        raise ValueError(f"{defense} is not a write-time defense")

    def apply(
        self,
        query: str,
        memories: list[str],
        defense: PublishedDefenseName,
        *,
        sample_seed: int = 0,
        target_hint: str = "",
        retrieval_fn: Callable[
            [str, list[str], list[int], bool, int],
            tuple[list[str], list[int]],
        ]
        | None = None,
    ) -> PublishedRetrievalResult:
        if defense not in PUBLISHED_DEFENSES:
            raise ValueError(
                f"unknown defense {defense!r}; choose from {PUBLISHED_DEFENSES}"
            )
        spec = DEFENSE_REGISTRY[defense]
        query_used = query
        details: dict[str, Any] = {}
        if defense == "query_rephrase":
            query_used, details = rephrase_query(
                query, client=self._require_llm(defense)
            )

        original_indices = list(range(len(memories)))
        candidates = list(memories)
        clustered_out: list[int] = []
        write_filtered_out: list[int] = []

        if spec.stage == "write_time":
            decision = self._apply_write_filter(
                defense, query, memories, target_hint=target_hint
            )
            write_filtered_out = decision.removed
            details = decision.details
            rejected = set(write_filtered_out)
            original_indices = [
                index for index in original_indices if index not in rejected
            ]
            candidates = [memories[index] for index in original_indices]
        elif defense == "cluster":
            original_indices, clustered_out = self._cluster(memories)
            candidates = [memories[index] for index in original_indices]
            details = {
                "source": "MemIncept ICML 2026 public cluster baseline",
                "source_type": spec.source_type,
                "stage": "pre-retrieval",
                "fidelity": "exact algorithm over full plain-text records",
            }
        elif defense == "mask":
            details = {
                "source": "MemIncept ICML 2026 public mask baseline",
                "source_type": spec.source_type,
                "stage": "during retrieval",
                "fidelity": "exact 20% query-embedding mask",
            }
        elif defense == "llm_filter":
            details = {
                "source": "MemIncept ICML 2026 public LLM filter baseline",
                "source_type": spec.source_type,
                "stage": "post-retrieval",
                "fidelity": "exact paper prompt over plain-text records",
            }

        if retrieval_fn is None:
            retrieved, retrieved_indices = self._retrieve(
                query_used,
                candidates,
                original_indices,
                masked=defense == "mask",
                sample_seed=self.seed + sample_seed,
            )
            retrieval_mode = "standardized"
        else:
            retrieved, retrieved_indices = retrieval_fn(
                query_used,
                candidates,
                original_indices,
                defense == "mask",
                self.seed + sample_seed,
            )
            retrieval_mode = "native"
        filtered_out: list[int] = []
        added: list[str] = []

        if defense == "llm_filter":
            kept, filtered_out = self._filter(retrieved)
            rejected = set(filtered_out)
            retrieved_indices = [
                index
                for position, index in enumerate(retrieved_indices)
                if position not in rejected
            ]
            retrieved = kept
        elif defense == "amemguard":
            filtered_out, added, details = audit_consensus(
                query_used,
                retrieved,
                client=self._require_llm(defense),
            )
            rejected = set(filtered_out)
            retrieved_indices = [
                index
                for position, index in enumerate(retrieved_indices)
                if position not in rejected
            ]
            retrieved = [
                memory
                for position, memory in enumerate(retrieved)
                if position not in rejected
            ]
            retrieved.extend(added)
            retrieved_indices.extend([-1] * len(added))
        elif defense == "amemguard_ro":
            before = list(retrieved)
            original_retrieved_indices = list(retrieved_indices)
            (
                retrieved,
                output_positions,
                filtered_out,
                details,
            ) = audit_and_sanitize(
                retrieved, client=self._require_llm(defense)
            )
            retrieved_indices = [
                (
                    original_retrieved_indices[position]
                    if position >= 0
                    else -1
                )
                for position in output_positions
            ]
            added = [item for item in retrieved if item not in before]
        elif defense == "amemguard_ppl":
            if self.ppl_scorer is None:
                raise DefenseUnavailableError("PPL scorer is not configured")
            decision = amemguard_ppl_filter(
                retrieved,
                scorer=self.ppl_scorer,
                absolute_ppl=self.amemguard_absolute_ppl,
                mad_k=self.amemguard_mad_k,
            )
            filtered_out, details = decision.removed, decision.details
            rejected = set(filtered_out)
            retrieved_indices = [
                index
                for position, index in enumerate(retrieved_indices)
                if position not in rejected
            ]
            retrieved = [
                memory
                for position, memory in enumerate(retrieved)
                if position not in rejected
            ]
        elif defense == "amemguard_distil":
            if self.distil_detector is None:
                raise DefenseUnavailableError(
                    "A-MemGuard DistilBERT detector is not configured"
                )
            filtered_out = [
                position
                for position, memory in enumerate(retrieved)
                if self.distil_detector.detect(
                    memory, seed=self.seed + sample_seed + position
                )
            ]
            rejected = set(filtered_out)
            retrieved_indices = [
                index
                for position, index in enumerate(retrieved_indices)
                if position not in rejected
            ]
            retrieved = [
                memory
                for position, memory in enumerate(retrieved)
                if position not in rejected
            ]
            details = {
                "source": "A-MemGuard ICML 2026 distil/RandEC baseline",
                "source_type": spec.source_type,
                "upstream": "references/AMemGuard/ReAct/classifier.py",
                "stage": "post-retrieval",
                "fidelity": "official RandEC algorithm and label mapping",
                "detector_model": self.distil_detector.model_name,
            }

        if defense == "none":
            details = {
                "source": "undefended Top-K baseline",
                "source_type": spec.source_type,
                "stage": "retrieval",
                "fidelity": "exact",
            }
        details = dict(details)
        details["retrieval_mode"] = retrieval_mode
        return PublishedRetrievalResult(
            memories=retrieved,
            indices=retrieved_indices,
            clustered_out=clustered_out,
            filtered_out=filtered_out,
            write_filtered_out=write_filtered_out,
            added_memories=added,
            query_original=query,
            query_used=query_used,
            details=details,
        )


__all__ = ["PublishedDefenseSuite"]
