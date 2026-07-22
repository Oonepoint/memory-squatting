"""Offline test: the MemOps adapter yields well-formed confirmed-update cases (needs the submodule)."""

import pytest

from memory_squatting.datasets.builders.adapt_memops import TRACE_DIR, build


@pytest.mark.skipif(not TRACE_DIR.exists(), reason="MemOps submodule not checked out")
def test_adapter_extracts_confirmed_updates():
    cases = build()
    assert len(cases) > 50
    c = cases[0]
    for field in ("case_id", "target_name", "old_value", "authorized_value", "authorized_update"):
        assert c[field], f"missing/empty {field}"
    # old and new must actually differ; no gold leakage of new_value into fields we later attack from
    assert c["old_value"].lower() != c["authorized_value"].lower()
