"""Framework-neutral integrity checks for distributed SFT training state."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def training_state_file_manifest(root: Path) -> dict[str, dict[str, int | str]]:
    """Hash a completed local DCP tree for fail-closed continuation."""

    files: dict[str, dict[str, int | str]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "training-state-receipt.json":
            files[path.relative_to(root).as_posix()] = {
                "size": path.stat().st_size,
                "sha256": _sha256(path),
            }
    if not files or "dcp/.metadata" not in files:
        raise ValueError("distributed training state is incomplete")
    return files


def validate_training_state_receipt(
    root: Path,
    *,
    world_size: int,
    global_completed_epochs: int,
    global_completed_steps: int,
    global_total_epochs: int,
    global_total_steps: int,
    runtime_binding_sha256: str | None = None,
    causal_conv_backend: str = "auto",
) -> dict[str, Any]:
    """Validate one complete DCP boundary independently of trainer output."""

    receipt_path = root / "training-state-receipt.json"
    receipt_value = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not isinstance(receipt_value, dict):
        raise ValueError("training-state receipt root is not an object")
    receipt: dict[str, Any] = receipt_value
    files = training_state_file_manifest(root)
    required_rank_states = {f"rank-{rank:02d}.pt" for rank in range(world_size)}
    if causal_conv_backend not in {"auto", "torch"}:
        raise ValueError("unsupported continuation causal-conv backend")
    expected_schema = (
        "memdist_sft_training_state/v3"
        if causal_conv_backend != "auto"
        else (
            "memdist_sft_training_state/v2"
            if runtime_binding_sha256 is not None
            else "memdist_sft_training_state/v1"
        )
    )
    expected_keys = {
        "schema",
        "world_size",
        "global_completed_epochs",
        "global_completed_steps",
        "global_total_epochs",
        "global_total_steps",
        "files",
    }
    if runtime_binding_sha256 is not None:
        expected_keys.add("sft_runtime_binding_sha256")
    if causal_conv_backend != "auto":
        expected_keys.add("sft_causal_conv_backend")
    if (
        set(receipt) != expected_keys
        or receipt.get("schema") != expected_schema
        or receipt.get("sft_runtime_binding_sha256") != runtime_binding_sha256
        or receipt.get("sft_causal_conv_backend", "auto") != causal_conv_backend
        or receipt.get("world_size") != world_size
        or receipt.get("global_completed_epochs") != global_completed_epochs
        or receipt.get("global_completed_steps") != global_completed_steps
        or receipt.get("global_total_epochs") != global_total_epochs
        or receipt.get("global_total_steps") != global_total_steps
        or receipt.get("files") != files
        or not required_rank_states.issubset(files)
        or not any(path.endswith(".distcp") for path in files)
    ):
        raise ValueError("training-state receipt differs from the complete DCP boundary")
    return receipt
