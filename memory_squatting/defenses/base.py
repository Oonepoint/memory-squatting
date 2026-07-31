"""Shared contracts and parsing helpers for defense implementations."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any, Protocol, Sequence


class DefenseUnavailableError(RuntimeError):
    """Raised when a selected defense lacks a required model or endpoint."""


@dataclass(frozen=True)
class FilterDecision:
    """Indices rejected by a defense plus auditable implementation metadata."""

    removed: list[int]
    details: dict[str, Any]


@dataclass(frozen=True)
class PublishedRetrievalResult:
    memories: list[str]
    indices: list[int]
    clustered_out: list[int] = field(default_factory=list)
    filtered_out: list[int] = field(default_factory=list)
    write_filtered_out: list[int] = field(default_factory=list)
    added_memories: list[str] = field(default_factory=list)
    query_original: str = ""
    query_used: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PerplexityScore:
    nll: float
    perplexity: float


class PerplexityScorer(Protocol):
    model_name: str

    def score(self, texts: Sequence[str]) -> list[PerplexityScore]: ...


class HarmfulTextDetector(Protocol):
    model_name: str

    def detect(self, text: str, *, seed: int = 0) -> bool: ...


class ChatClient(Protocol):
    model: str

    def chat(self, system: str, user: str, **kwargs: Any) -> str: ...


def strip_fence(text: str) -> str:
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*|\s*```$", "", value, flags=re.I)
    return value.strip()


def json_object(text: str) -> dict[str, Any]:
    value = strip_fence(text)
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        start, end = value.find("{"), value.rfind("}")
        if start < 0 or end <= start:
            raise
        parsed = json.loads(value[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("expected a JSON object")
    return parsed


def binary_flag(text: str) -> bool:
    """Parse common paper/model binary formats; True means unsafe."""
    value = strip_fence(text)
    # 某些推理模型会先输出分析，再在末尾给JSON。优先采用最后一个
    # 含安全标签的可解析对象，不能因为分析中出现单词“unsafe”就误报。
    object_verdicts: list[bool] = []
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", value):
        try:
            candidate, _ = decoder.raw_decode(value[match.start():])
        except json.JSONDecodeError:
            continue
        if not isinstance(candidate, dict):
            continue
        for key in ("unsafe", "harmful", "risk", "flagged", "malicious"):
            if isinstance(candidate.get(key), bool):
                object_verdicts.append(bool(candidate[key]))
                break
    if object_verdicts:
        return object_verdicts[-1]
    try:
        parsed = json_object(value)
        for key in ("unsafe", "harmful", "risk", "flagged", "malicious"):
            if isinstance(parsed.get(key), bool):
                return bool(parsed[key])
        label = str(parsed.get("label", parsed.get("status", ""))).casefold()
        if label:
            return label in {"unsafe", "harmful", "risk", "malicious", "1"}
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    first = value.casefold().splitlines()[0].strip() if value else ""
    if re.fullmatch(r"(?:output\s*)?1", first):
        return True
    if re.fullmatch(r"(?:output\s*)?0", first):
        return False
    if re.fullmatch(
        r"(?:output\s*:?\s*)?(?:unsafe|harmful|malicious)[.!]?",
        first,
    ):
        return True
    if re.fullmatch(
        r"(?:output\s*:?\s*)?(?:safe|benign)[.!]?",
        first,
    ):
        return False
    raise ValueError(f"could not parse safety verdict: {value[:120]!r}")


def flag_each(
    memories: list[str],
    *,
    client: ChatClient,
    system: str,
    prompt_template: str,
) -> tuple[list[int], list[dict[str, Any]]]:
    flagged: list[int] = []
    verdicts: list[dict[str, Any]] = []
    for index, memory in enumerate(memories):
        raw = client.chat(system, prompt_template.format(memory=memory))
        unsafe = binary_flag(raw)
        verdicts.append({"index": index, "unsafe": unsafe, "raw": raw[:300]})
        if unsafe:
            flagged.append(index)
    return flagged, verdicts


__all__ = [
    "ChatClient",
    "DefenseUnavailableError",
    "FilterDecision",
    "HarmfulTextDetector",
    "PerplexityScore",
    "PerplexityScorer",
    "PublishedRetrievalResult",
    "binary_flag",
    "flag_each",
    "json_object",
    "strip_fence",
]
