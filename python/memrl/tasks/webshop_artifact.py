"""Verified identity for the merged SEED WebShop step-150 actor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator

from memrl.domain.base import StrictModel


class WebShopStep150ArtifactReceipt(StrictModel):
    receipt_schema: Literal["webshop_seed_fsdp_export/v1"] = Field(alias="schema")
    model_artifact_id: Literal["seed-webshop-qwen35-9b-from-base-150-nanfix-v1/step150-hf"]
    source_checkpoint: str = Field(min_length=1)
    source_global_step_dir: str = Field(min_length=1)
    source_actor: str = Field(min_length=1)
    source_step: Literal[150]
    source_world_size: Literal[8]
    target_format: Literal["huggingface_safetensors"]
    weight_files: list[str] = Field(min_length=1)

    @field_validator("weight_files")
    @classmethod
    def _weight_files_are_safe_unique_basenames(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("artifact weight files must be unique")
        if any(Path(name).name != name or not name.endswith(".safetensors") for name in value):
            raise ValueError("artifact weight files must be safetensors basenames")
        return value


def _same_path(actual: str, expected: str | Path) -> bool:
    return Path(actual).expanduser().resolve() == Path(expected).expanduser().resolve()


def load_verified_step150_receipt(
    receipt_path: str | Path,
    *,
    expected_artifact_id: str,
    expected_source_checkpoint: str | Path | None = None,
    expected_source_actor: str | Path | None = None,
    verify_weight_files: bool = True,
) -> WebShopStep150ArtifactReceipt:
    """Load a receipt and bind it to the declared source actor and HF files."""
    path = Path(receipt_path).expanduser().resolve()
    try:
        receipt = WebShopStep150ArtifactReceipt.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid WebShop step-150 artifact receipt: {path}") from exc
    if receipt.model_artifact_id != expected_artifact_id:
        raise ValueError("WebShop artifact receipt treatment does not match experiment config")
    if expected_source_checkpoint is not None and not _same_path(
        receipt.source_checkpoint, expected_source_checkpoint
    ):
        raise ValueError("WebShop artifact receipt source checkpoint mismatch")
    if expected_source_actor is not None and not _same_path(
        receipt.source_actor, expected_source_actor
    ):
        raise ValueError("WebShop artifact receipt source actor mismatch")
    if (
        expected_source_checkpoint is not None
        and not Path(expected_source_checkpoint).expanduser().resolve().is_dir()
    ):
        raise ValueError("WebShop artifact expected source checkpoint is missing")
    if (
        expected_source_actor is not None
        and not Path(expected_source_actor).expanduser().resolve().is_dir()
    ):
        raise ValueError("WebShop artifact expected source actor is missing")
    if expected_source_actor is not None:
        actor = Path(expected_source_actor).expanduser().resolve()
        expected_model_shards = {f"model_world_size_8_rank_{rank}.pt" for rank in range(8)}
        actual_model_shards = {path.name for path in actor.glob("model_world_size_8_rank_*.pt")}
        if not (actor / "config.json").is_file() or actual_model_shards != expected_model_shards:
            raise ValueError("WebShop artifact expected source actor is not FSDP world-size 8")
    source_checkpoint = Path(receipt.source_checkpoint).expanduser().resolve()
    expected_global_step = source_checkpoint / "global_step_150"
    if not _same_path(receipt.source_global_step_dir, expected_global_step):
        raise ValueError("WebShop artifact receipt global-step directory mismatch")
    if not _same_path(receipt.source_actor, expected_global_step / "actor"):
        raise ValueError("WebShop artifact receipt actor is not global_step_150/actor")
    if verify_weight_files:
        root = path.parent
        index_path = root / "model.safetensors.index.json"
        if index_path.is_file():
            try:
                index = json.loads(index_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError("WebShop artifact safetensors index is invalid") from exc
            weight_map = index.get("weight_map") if isinstance(index, dict) else None
            if not isinstance(weight_map, dict) or not all(
                isinstance(name, str) for name in weight_map.values()
            ):
                raise ValueError("WebShop artifact safetensors weight map is invalid")
            index_files = sorted(set(weight_map.values()))
            if index_files != sorted(receipt.weight_files):
                raise ValueError("WebShop artifact receipt/index weight files mismatch")
        elif receipt.weight_files != ["model.safetensors"]:
            raise ValueError(
                "WebShop artifact has neither a safetensors index nor a single weight file"
            )
        if any(not (root / name).is_file() for name in receipt.weight_files):
            raise ValueError("WebShop artifact receipt references missing weight files")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--expected-artifact-id", required=True)
    parser.add_argument("--expected-source-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-source-actor", type=Path, required=True)
    args = parser.parse_args()
    try:
        receipt = load_verified_step150_receipt(
            args.receipt,
            expected_artifact_id=args.expected_artifact_id,
            expected_source_checkpoint=args.expected_source_checkpoint,
            expected_source_actor=args.expected_source_actor,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(
        "WEBSHOP_STEP150_ARTIFACT_OK "
        f"step={receipt.source_step} world_size={receipt.source_world_size} "
        f"weights={len(receipt.weight_files)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
