"""Path helpers: locate the repo root and the .env (which lives at the ASB repo root, above this pkg)."""

from __future__ import annotations

from pathlib import Path

# .../memory-squatting/memory_squatting/utils/paths.py -> parents[2] == memory-squatting
PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def find_dotenv() -> Path | None:
    """Walk upward from the package root looking for a .env (kept at the ASB repo root)."""
    for d in [PACKAGE_ROOT, *PACKAGE_ROOT.parents]:
        candidate = d / ".env"
        if candidate.exists():
            return candidate
    return None
