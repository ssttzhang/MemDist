"""Durably publish accepted campaign boundaries to shared storage."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path

from memdist.benchmarks.memrl_command import MemorySource

MIN_FREE_RESERVE_BYTES = 64 * 1024**3


def _materialized_bytes(path: Path) -> int:
    if not path.is_dir():
        return path.stat().st_size
    total = 0
    seen_directories: set[tuple[int, int]] = set()
    for directory, names, files in os.walk(path, followlinks=True):
        root_stat = os.stat(directory)
        root_identity = (root_stat.st_dev, root_stat.st_ino)
        if root_identity in seen_directories:
            names[:] = []
            continue
        seen_directories.add(root_identity)
        for name in names[:]:
            child_stat = os.stat(Path(directory) / name)
            if (child_stat.st_dev, child_stat.st_ino) in seen_directories:
                names.remove(name)
        total += sum((Path(directory) / name).stat().st_size for name in files)
    return total


def publish_accepted_boundary(
    *,
    export_root: Path,
    accepted_update: int,
    outer_iteration: int,
    model_id: str,
    memory: MemorySource,
    receipt: Mapping[str, object],
) -> Path:
    """Copy the model, Memory source and SFT decisions, then publish atomically."""

    model = Path(model_id)
    decisions = model.parent.parent / "policy-decisions.jsonl"
    required = {
        "model checkpoint": model,
        "Memory checkpoint": memory.checkpoint_dir,
        "Memory artifacts": memory.artifact_root,
        "SFT decisions": decisions,
    }
    missing = [f"{label}: {path}" for label, path in required.items() if not path.exists()]
    if missing:
        raise FileNotFoundError("accepted boundary assets are missing: " + "; ".join(missing))

    name = f"accepted-{accepted_update:02d}-outer-{outer_iteration:02d}"
    destination = export_root / name
    staging = export_root / f".{name}.partial-{os.getpid()}"
    export_root.mkdir(parents=True, exist_ok=True)
    if destination.exists() or staging.exists():
        raise FileExistsError(f"accepted boundary export already exists: {destination}")
    source_bytes = sum(_materialized_bytes(path) for path in required.values())
    free_before = shutil.disk_usage(export_root).free
    required_free = source_bytes + MIN_FREE_RESERVE_BYTES
    if free_before < required_free:
        raise OSError(
            "insufficient shared storage for accepted boundary: "
            f"free={free_before}, source={source_bytes}, reserve={MIN_FREE_RESERVE_BYTES}"
        )

    staging.mkdir()
    try:
        # Dereference node-local symlinks so the shared boundary remains usable
        # after the worker that produced it has disappeared.
        shutil.copytree(model, staging / "model-checkpoint", symlinks=False)
        shutil.copytree(memory.checkpoint_dir, staging / "memory-checkpoint", symlinks=False)
        shutil.copytree(memory.artifact_root, staging / "memory-artifacts", symlinks=False)
        shutil.copy2(decisions, staging / "policy-decisions.jsonl", follow_symlinks=True)
        boundary_receipt = {
            **receipt,
            "accepted_update": accepted_update,
            "outer_iteration": outer_iteration,
            "source_model_id": str(model),
            "memory_manifest_hash": memory.manifest_hash,
            "source_bytes": source_bytes,
            "free_before": free_before,
            "minimum_free_reserve_bytes": MIN_FREE_RESERVE_BYTES,
            "assets": {
                "model_checkpoint": "model-checkpoint",
                "memory_checkpoint": "memory-checkpoint",
                "memory_artifacts": "memory-artifacts",
                "policy_decisions": "policy-decisions.jsonl",
            },
        }
        (staging / "receipt.json").write_text(
            json.dumps(boundary_receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return destination
