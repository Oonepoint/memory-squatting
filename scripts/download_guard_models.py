"""Download the two guard-model snapshots used by the defense benchmark."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import time


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_hf_file(
    url: str,
    destination: Path,
    expected_size: int,
    expected_sha256: str,
) -> None:
    import requests

    if destination.is_file() and destination.stat().st_size == expected_size:
        if _sha256(destination) == expected_sha256:
            print(f"SKIP_VALID {destination.name}", flush=True)
            return
    part = destination.with_name(destination.name + ".part")
    for attempt in range(1, 11):
        start = part.stat().st_size if part.exists() else 0
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes={start}-"} if start else {},
                stream=True,
                allow_redirects=True,
                timeout=(30, 90),
            ) as response:
                response.raise_for_status()
                append = start > 0 and response.status_code == 206
                mode = "ab" if append else "wb"
                with part.open(mode) as handle:
                    for chunk in response.iter_content(8 * 1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            if part.stat().st_size != expected_size:
                raise RuntimeError(
                    f"size mismatch: {part.stat().st_size} != {expected_size}"
                )
            if _sha256(part) != expected_sha256:
                raise RuntimeError(f"SHA-256 mismatch: {destination.name}")
            os.replace(part, destination)
            print(f"FILE_COMPLETE {destination.name}", flush=True)
            return
        except Exception as exc:
            if attempt == 10:
                raise
            print(
                f"RETRY {destination.name} attempt={attempt}: {exc}",
                flush=True,
            )
            time.sleep(min(attempt * 5, 30))


def _download_huggingface(
    repo_id: str, destination: Path, max_workers: int
) -> None:
    from huggingface_hub import HfApi, hf_hub_url, snapshot_download

    snapshot_download(
        repo_id=repo_id,
        local_dir=destination,
        ignore_patterns=["*.safetensors"],
        max_workers=max_workers,
    )
    info = HfApi().model_info(repo_id, files_metadata=True)
    weights = [
        item
        for item in info.siblings
        if item.rfilename.endswith(".safetensors")
    ]
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for item in weights:
            if item.size is None or item.lfs is None:
                raise RuntimeError(f"missing metadata: {item.rfilename}")
            futures.append(
                executor.submit(
                    _download_hf_file,
                    hf_hub_url(repo_id, item.rfilename, revision=info.sha),
                    destination / item.rfilename,
                    item.size,
                    item.lfs.sha256,
                )
            )
        for future in futures:
            future.result()

MODELS = {
    "llama_guard": {
        "provider": "modelscope",
        "repo_id": "LLM-Research/Llama-Guard-3-8B",
        "directory": "Llama-Guard-3-8B",
        # The repository duplicates the same weights in original/*.pth.
        "ignore_patterns": ["original/*"],
    },
    "gpt_oss_safeguard": {
        "provider": "huggingface",
        "repo_id": "openai/gpt-oss-safeguard-20b",
        "directory": "GPT-OSS-Safeguard-20B",
        "ignore_patterns": [],
    },
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models",
    )
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    spec = MODELS[args.model]
    destination = args.models_dir.resolve() / spec["directory"]
    destination.mkdir(parents=True, exist_ok=True)
    print(f"repo={spec['repo_id']}", flush=True)
    print(f"destination={destination}", flush=True)
    if spec["provider"] == "modelscope":
        from modelscope import snapshot_download

        snapshot_download(
            model_id=spec["repo_id"],
            local_dir=str(destination),
            ignore_patterns=spec["ignore_patterns"],
            max_workers=args.max_workers,
        )
    else:
        _download_huggingface(
            spec["repo_id"],
            destination,
            args.max_workers,
        )
    print("DOWNLOAD_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
