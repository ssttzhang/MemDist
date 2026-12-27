"""Create an immutable SGLang-compatible view of a text-only Qwen3.5 checkpoint."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import shutil
import stat
from contextlib import ExitStack
from pathlib import Path
from typing import Literal

import torch
from pydantic import Field, model_validator
from safetensors import safe_open
from safetensors.torch import save_file

from memdist.contracts.base import StrictModel, atomic_write_json

_BASE_PROCESSOR_FILES = ("preprocessor_config.json", "video_preprocessor_config.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_file_durable(source: Path, destination: Path) -> None:
    with source.open("rb") as source_handle, destination.open("xb") as destination_handle:
        shutil.copyfileobj(source_handle, destination_handle)
        source_mode = stat.S_IMODE(os.fstat(source_handle.fileno()).st_mode)
        os.fchmod(destination_handle.fileno(), source_mode)
        destination_handle.flush()
        os.fsync(destination_handle.fileno())


def deployment_file_matches_source(source: Path, deployed: Path) -> bool:
    """Accept a source hardlink or an EXDEV fallback copy with identical bytes and mode."""

    source_stat = source.stat()
    deployed_stat = deployed.stat()
    if stat.S_IMODE(source_stat.st_mode) != stat.S_IMODE(deployed_stat.st_mode):
        return False
    if source_stat.st_dev == deployed_stat.st_dev:
        return source_stat.st_ino == deployed_stat.st_ino
    return source_stat.st_size == deployed_stat.st_size and _sha256(source) == _sha256(deployed)


class DeploymentExportReceipt(StrictModel):
    schema_version: Literal[
        "memdist_qwen35_sglang_export/v2", "memdist_qwen35_sglang_export/v3"
    ] = "memdist_qwen35_sglang_export/v3"
    source_checkpoint: str = Field(min_length=1)
    source_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_index_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    base_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    deployed_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_model_type: Literal[
        "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"
    ]
    deployed_model_type: Literal["qwen3_5", "qwen3_5_moe"]
    source_architecture: Literal["Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM"]
    deployed_architecture: Literal[
        "Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration"
    ]
    source_weight_keys: int = Field(gt=0)
    direct_base_key_matches: int = Field(ge=0)
    language_prefix_matches: int = Field(ge=0)
    unpacked_expert_matches: int = Field(default=0, ge=0)
    overlaid_weight_keys: int = Field(default=0, ge=0)
    export_strategy: Literal["text_hardlink", "official_base_overlay"] = "text_hardlink"
    hardlinked_files: tuple[str, ...] = ()
    materialized_files: tuple[str, ...] = ()
    materialized_file_sizes: dict[str, int] = Field(default_factory=dict)
    base_index_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    deployed_index_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    base_processor_file_sha256: dict[str, str]

    @model_validator(mode="after")
    def _all_weights_have_a_known_base_mapping(self) -> DeploymentExportReceipt:
        if (
            self.direct_base_key_matches
            + self.language_prefix_matches
            + self.unpacked_expert_matches
            != self.source_weight_keys
        ):
            raise ValueError("not every trained tensor has a known base-model key mapping")
        families = {
            "qwen3_5": "dense",
            "qwen3_5_text": "dense",
            "qwen3_5_moe": "moe",
            "qwen3_5_moe_text": "moe",
            "Qwen3_5ForCausalLM": "dense",
            "Qwen3_5ForConditionalGeneration": "dense",
            "Qwen3_5MoeForCausalLM": "moe",
            "Qwen3_5MoeForConditionalGeneration": "moe",
        }
        identities = (
            self.source_model_type,
            self.deployed_model_type,
            self.source_architecture,
            self.deployed_architecture,
        )
        if len({families[item] for item in identities}) != 1:
            raise ValueError("source and deployment Qwen3.5 families differ")
        if self.export_strategy == "text_hardlink":
            if not self.hardlinked_files or self.materialized_files:
                raise ValueError("text hardlink export has invalid file accounting")
        else:
            if self.hardlinked_files or not self.materialized_files:
                raise ValueError("official base overlay has invalid file accounting")
            if set(self.materialized_files) != set(self.materialized_file_sizes):
                raise ValueError("materialized file accounting differs")
            if self.base_index_sha256 is None or self.deployed_index_sha256 is None:
                raise ValueError("official base overlay requires index identities")
            if self.overlaid_weight_keys <= 0:
                raise ValueError("official base overlay did not replace any target tensors")
        return self


def _load_json(path: Path) -> dict[str, object]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return document


def _weight_keys(index: dict[str, object], *, label: str) -> set[str]:
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"{label} checkpoint has no weight map")
    if not all(
        isinstance(key, str) and isinstance(value, str) for key, value in weight_map.items()
    ):
        raise ValueError(f"{label} checkpoint weight map is malformed")
    return set(weight_map)


def _base_language_key(key: str) -> str | None:
    if key == "lm_head.weight":
        return key
    if key.startswith("model.") and not key.startswith("model.language_model."):
        return "model.language_model." + key.removeprefix("model.")
    return None


_UNPACKED_EXPERT_KEY = re.compile(
    r"model(?:\.language_model)?\.layers\.(?P<layer>[0-9]+)\.mlp\.experts\."
    r"(?P<expert>[0-9]+)\.(?P<projection>gate_proj|up_proj|down_proj)\.weight"
)


def _base_packed_expert_key(key: str, *, num_experts: int) -> str | None:
    """Map HF's saved per-expert layout to Qwen's packed base-weight identity.

    SGLang's Qwen3.5 loader explicitly accepts these per-expert names and packs
    them while loading. The base key is used here only to prove that the target
    layer and packed projection exist in the official checkpoint.
    """
    match = _UNPACKED_EXPERT_KEY.fullmatch(key)
    if match is None or int(match["expert"]) >= num_experts:
        return None
    packed = "down_proj" if match["projection"] == "down_proj" else "gate_up_proj"
    return f"model.language_model.layers.{match['layer']}.mlp.experts.{packed}"


def _load_tensor(
    root: Path,
    weight_map: dict[str, str],
    key: str,
    *,
    handles: dict[str, object] | None = None,
) -> torch.Tensor:
    if handles is not None:
        return handles[weight_map[key]].get_tensor(key)
    with safe_open(root / weight_map[key], framework="pt", device="cpu") as handle:
        return handle.get_tensor(key)


def _packed_expert_tensor(
    *,
    source: Path,
    source_map: dict[str, str],
    base_key: str,
    unpacked_source_keys: set[str],
    num_experts: int,
    handles: dict[str, object],
) -> tuple[torch.Tensor, set[str]]:
    projection = base_key.rsplit(".", 1)[1]
    keyed = {}
    for key in unpacked_source_keys:
        match = _UNPACKED_EXPERT_KEY.fullmatch(key)
        if match is None:
            raise ValueError(f"invalid unpacked expert key: {key}")
        keyed[(int(match["expert"]), match["projection"])] = key
    if projection == "gate_up_proj":
        gate_keys = [keyed.get((expert, "gate_proj")) for expert in range(num_experts)]
        up_keys = [keyed.get((expert, "up_proj")) for expert in range(num_experts)]
        if any(key is None for key in gate_keys + up_keys):
            raise ValueError(f"incomplete unpacked gate/up experts for {base_key}")
        consumed = set(gate_keys + up_keys)
        sample = _load_tensor(source, source_map, gate_keys[0], handles=handles)
        width, hidden = sample.shape
        packed = torch.empty((num_experts, width * 2, hidden), dtype=sample.dtype)
        for expert, (gate_key, up_key) in enumerate(zip(gate_keys, up_keys, strict=True)):
            packed[expert, :width].copy_(
                _load_tensor(source, source_map, gate_key, handles=handles)
            )
            packed[expert, width:].copy_(
                _load_tensor(source, source_map, up_key, handles=handles)
            )
        return packed, consumed
    if projection == "down_proj":
        down_keys = [keyed.get((expert, "down_proj")) for expert in range(num_experts)]
        if any(key is None for key in down_keys):
            raise ValueError(f"incomplete unpacked down experts for {base_key}")
        consumed = set(down_keys)
        sample = _load_tensor(source, source_map, down_keys[0], handles=handles)
        hidden, width = sample.shape
        packed = torch.empty((num_experts, hidden, width), dtype=sample.dtype)
        for expert, down_key in enumerate(down_keys):
            packed[expert].copy_(
                _load_tensor(source, source_map, down_key, handles=handles)
            )
        return packed, consumed
    raise ValueError(f"unexpected packed expert key: {base_key}")


def _materialize_official_base_overlay(
    *,
    source: Path,
    base: Path,
    output_dir: Path,
    source_index: dict[str, object],
    base_index: dict[str, object],
    num_experts: int,
) -> tuple[list[str], dict[str, int], int, int]:
    source_map = source_index["weight_map"]
    base_map = base_index["weight_map"]
    assert isinstance(source_map, dict) and isinstance(base_map, dict)
    remapped_to_source = {
        mapped: key
        for key in source_map
        if (mapped := _base_language_key(key)) is not None and mapped in base_map
    }
    unpacked_by_base: dict[str, set[str]] = {}
    for key in source_map:
        mapped = _base_packed_expert_key(key, num_experts=num_experts)
        if mapped is not None:
            unpacked_by_base.setdefault(mapped, set()).add(key)

    base_shards = sorted(set(base_map.values()))
    materialized: list[str] = []
    sizes: dict[str, int] = {}
    consumed: set[str] = set()
    overlaid = 0
    total_tensor_bytes = 0
    with ExitStack() as stack:
        source_handles = {
            shard: stack.enter_context(
                safe_open(source / shard, framework="pt", device="cpu")
            )
            for shard in sorted(set(source_map.values()))
        }
        for shard in base_shards:
            shard_keys = [key for key, name in base_map.items() if name == shard]
            with safe_open(base / shard, framework="pt", device="cpu") as handle:
                tensors = {key: handle.get_tensor(key) for key in shard_keys}
                metadata = handle.metadata()
            for base_key in shard_keys:
                candidate = None
                if base_key in source_map:
                    candidate = _load_tensor(
                        source, source_map, base_key, handles=source_handles
                    )
                    consumed.add(base_key)
                elif base_key in remapped_to_source:
                    source_key = remapped_to_source[base_key]
                    candidate = _load_tensor(
                        source, source_map, source_key, handles=source_handles
                    )
                    consumed.add(source_key)
                elif base_key in unpacked_by_base:
                    candidate, packed_sources = _packed_expert_tensor(
                        source=source,
                        source_map=source_map,
                        base_key=base_key,
                        unpacked_source_keys=unpacked_by_base[base_key],
                        num_experts=num_experts,
                        handles=source_handles,
                    )
                    consumed.update(packed_sources)
                if candidate is not None:
                    expected = tensors[base_key]
                    if candidate.shape != expected.shape:
                        raise ValueError(
                            f"trained tensor differs from official shape: {base_key}"
                        )
                    tensors[base_key] = candidate
                    overlaid += 1
            total_tensor_bytes += sum(
                tensor.numel() * tensor.element_size() for tensor in tensors.values()
            )
            destination = output_dir / shard
            save_file(tensors, destination, metadata=metadata)
            os.chmod(destination, stat.S_IMODE((base / shard).stat().st_mode))
            materialized.append(shard)
            sizes[shard] = destination.stat().st_size
    if consumed != set(source_map):
        missing = sorted(set(source_map) - consumed)
        raise ValueError(f"official base overlay did not consume source tensors: {missing[:3]}")
    return materialized, sizes, overlaid, total_tensor_bytes


def export_sglang_checkpoint(
    *, source_checkpoint: Path, base_checkpoint: Path, output_dir: Path
) -> DeploymentExportReceipt:
    source = source_checkpoint.resolve(strict=True)
    base = base_checkpoint.resolve(strict=True)
    if output_dir.exists():
        receipt_path = output_dir / "deployment-export.json"
        if not receipt_path.is_file():
            raise ValueError(f"deployment output exists without a receipt: {output_dir}")
        receipt = DeploymentExportReceipt.model_validate_json(
            receipt_path.read_text(encoding="utf-8")
        )
        expected = {
            "source_checkpoint": str(source),
            "source_config_sha256": _sha256(source / "config.json"),
            "source_index_sha256": _sha256(source / "model.safetensors.index.json"),
            "base_config_sha256": _sha256(base / "config.json"),
            "deployed_config_sha256": _sha256(output_dir / "config.json"),
        }
        observed = {name: getattr(receipt, name) for name in expected}
        if observed != expected:
            raise ValueError("existing deployment export no longer matches its source contract")
        for name in receipt.hardlinked_files:
            if not deployment_file_matches_source(source / name, output_dir / name):
                raise ValueError(f"deployment file differs from its recorded source: {name}")
        if receipt.export_strategy == "official_base_overlay":
            if _sha256(base / "model.safetensors.index.json") != receipt.base_index_sha256:
                raise ValueError("base weight index changed")
            if (
                _sha256(output_dir / "model.safetensors.index.json")
                != receipt.deployed_index_sha256
            ):
                raise ValueError("deployment weight index changed")
            base_index = _load_json(base / "model.safetensors.index.json")
            base_map = base_index["weight_map"]
            if not isinstance(base_map, dict):
                raise ValueError("base checkpoint weight map is malformed")
            expected_shards = set(base_map.values())
            if set(receipt.materialized_files) != expected_shards:
                raise ValueError("materialized shard list differs from base index")
            for name, expected_size in receipt.materialized_file_sizes.items():
                deployed_file = output_dir / name
                if (
                    not deployed_file.is_file()
                    or deployed_file.is_symlink()
                    or deployed_file.stat().st_size != expected_size
                ):
                    raise ValueError(f"materialized deployment file changed: {name}")
                expected_keys = {key for key, shard in base_map.items() if shard == name}
                with safe_open(base / name, framework="pt", device="cpu") as base_handle:
                    base_metadata = base_handle.metadata()
                with safe_open(deployed_file, framework="pt", device="cpu") as deployed_handle:
                    if set(deployed_handle.keys()) != expected_keys:
                        raise ValueError(f"materialized shard keys changed: {name}")
                    if deployed_handle.metadata() != base_metadata:
                        raise ValueError(f"materialized shard metadata changed: {name}")
        for name, expected_sha256 in receipt.base_processor_file_sha256.items():
            base_file = base / name
            deployed_file = output_dir / name
            if _sha256(base_file) != expected_sha256:
                raise ValueError(f"base processor metadata changed: {name}")
            if _sha256(deployed_file) != expected_sha256:
                raise ValueError(f"deployment processor metadata changed: {name}")
        return receipt

    source_config_path = source / "config.json"
    source_index_path = source / "model.safetensors.index.json"
    base_config_path = base / "config.json"
    base_index_path = base / "model.safetensors.index.json"
    required_paths = (
        source_config_path,
        source_index_path,
        base_config_path,
        base_index_path,
        *(base / name for name in _BASE_PROCESSOR_FILES),
    )
    for path in required_paths:
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"required checkpoint file is missing or unsafe: {path}")

    source_config = _load_json(source_config_path)
    base_config = _load_json(base_config_path)
    source_model_type = source_config.get("model_type")
    source_families = {
        "qwen3_5": ("qwen3_5", "Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration"),
        "qwen3_5_text": (
            "qwen3_5", "Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration"
        ),
        "qwen3_5_moe": (
            "qwen3_5_moe", "Qwen3_5MoeForCausalLM", "Qwen3_5MoeForConditionalGeneration"
        ),
        "qwen3_5_moe_text": (
            "qwen3_5_moe", "Qwen3_5MoeForCausalLM", "Qwen3_5MoeForConditionalGeneration"
        ),
    }
    if source_model_type not in source_families:
        raise ValueError(f"unexpected source model type: {source_model_type!r}")
    deployed_model_type, source_architecture, deployed_architecture = source_families[
        source_model_type
    ]
    if base_config.get("model_type") != deployed_model_type:
        raise ValueError(f"unexpected base model type: {base_config.get('model_type')!r}")
    if source_config.get("architectures") != [source_architecture]:
        raise ValueError(f"unexpected source architecture: {source_config.get('architectures')!r}")
    if base_config.get("architectures") != [deployed_architecture]:
        raise ValueError(f"unexpected base architecture: {base_config.get('architectures')!r}")

    source_index = _load_json(source_index_path)
    base_index = _load_json(base_index_path)
    source_keys = _weight_keys(source_index, label="source")
    base_keys = _weight_keys(base_index, label="base")
    direct = {key for key in source_keys if key in base_keys}
    remapped = {
        key
        for key in source_keys - direct
        if (mapped := _base_language_key(key)) is not None and mapped in base_keys
    }
    num_experts = source_config.get("num_experts")
    if not isinstance(num_experts, int) or num_experts <= 0:
        num_experts = 0
    unpacked_experts = {
        key
        for key in source_keys - direct - remapped
        if (
            mapped := _base_packed_expert_key(key, num_experts=num_experts)
        ) is not None
        and mapped in base_keys
    }
    unexpected = sorted(source_keys - direct - remapped - unpacked_experts)
    if unexpected:
        raise ValueError(f"trained checkpoint has unknown tensor keys: {unexpected[:3]}")

    # A text-only Transformers checkpoint uses ``model.layers.*`` while the
    # official conditional checkpoint loaded by SGLang uses
    # ``model.language_model.layers.*``.  Merely hardlinking the text shards
    # under the conditional config leaves those trained tensors invisible to
    # the conditional loader.  Materialize the official layout for both dense
    # and MoE text checkpoints so the validated mapping is also the layout
    # actually served.
    export_strategy: Literal["text_hardlink", "official_base_overlay"] = (
        "official_base_overlay"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    linked: list[str] = []
    materialized: list[str] = []
    materialized_sizes: dict[str, int] = {}
    overlaid_weight_keys = 0
    try:
        if export_strategy == "text_hardlink":
            for source_file in sorted(source.iterdir(), key=lambda item: item.name):
                if source_file.name in {
                    "config.json",
                    "deployment-export.json",
                    *_BASE_PROCESSOR_FILES,
                }:
                    continue
                if not source_file.is_file() or source_file.is_symlink():
                    raise ValueError(
                        f"source checkpoint contains a non-regular entry: {source_file}"
                    )
                destination = output_dir / source_file.name
                try:
                    os.link(source_file, destination)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    _copy_file_durable(source_file, destination)
                    if not deployment_file_matches_source(source_file, destination):
                        raise ValueError(
                            f"cross-device deployment copy failed verification: {source_file.name}"
                        ) from exc
                linked.append(source_file.name)
        else:
            base_shards = set(base_index["weight_map"].values())
            for base_file in sorted(base.iterdir(), key=lambda item: item.name):
                if base_file.name == ".cache":
                    # Hugging Face may leave a local cache directory or a
                    # symlink to one in an otherwise valid model checkout. It
                    # is runtime metadata, never part of a deployment export.
                    continue
                if base_file.name in {
                    "config.json",
                    "model.safetensors.index.json",
                    "deployment-export.json",
                } or base_file.name in base_shards:
                    continue
                if base_file.is_symlink():
                    # Local model mirrors commonly symlink optional Hub files.
                    # Never follow those links into the export.  Prefer the
                    # trainer-saved regular copy when one exists (notably the
                    # tokenizer), otherwise omit non-runtime metadata such as
                    # README and .gitattributes.
                    source_file = source / base_file.name
                    if source_file.is_file() and not source_file.is_symlink():
                        _copy_file_durable(source_file, output_dir / base_file.name)
                    continue
                if base_file.is_dir() and not base_file.is_symlink():
                    continue
                if not base_file.is_file() or base_file.is_symlink():
                    raise ValueError(f"base checkpoint contains an unsafe entry: {base_file}")
                _copy_file_durable(base_file, output_dir / base_file.name)
            (
                materialized,
                materialized_sizes,
                overlaid_weight_keys,
                deployed_tensor_bytes,
            ) = (
                _materialize_official_base_overlay(
                    source=source,
                    base=base,
                    output_dir=output_dir,
                    source_index=source_index,
                    base_index=base_index,
                    num_experts=num_experts,
                )
            )
            deployed_index = dict(base_index)
            deployed_metadata = dict(base_index.get("metadata") or {})
            deployed_metadata["total_size"] = deployed_tensor_bytes
            deployed_index["metadata"] = deployed_metadata
            atomic_write_json(
                output_dir / "model.safetensors.index.json", deployed_index
            )
        processor_hashes: dict[str, str] = {}
        for name in _BASE_PROCESSOR_FILES:
            base_file = base / name
            expected_sha256 = _sha256(base_file)
            if export_strategy == "text_hardlink":
                _copy_file_durable(base_file, output_dir / name)
            if _sha256(output_dir / name) != expected_sha256:
                raise ValueError(f"copied processor metadata failed verification: {name}")
            processor_hashes[name] = expected_sha256
        deployed_config_hash = atomic_write_json(output_dir / "config.json", base_config)
        receipt = DeploymentExportReceipt(
            source_checkpoint=str(source),
            source_config_sha256=_sha256(source_config_path),
            source_index_sha256=_sha256(source_index_path),
            base_config_sha256=_sha256(base_config_path),
            deployed_config_sha256=deployed_config_hash,
            source_model_type=source_model_type,
            deployed_model_type=deployed_model_type,
            source_architecture=source_architecture,
            deployed_architecture=deployed_architecture,
            source_weight_keys=len(source_keys),
            direct_base_key_matches=len(direct),
            language_prefix_matches=len(remapped),
            unpacked_expert_matches=len(unpacked_experts),
            overlaid_weight_keys=overlaid_weight_keys,
            export_strategy=export_strategy,
            hardlinked_files=tuple(linked),
            materialized_files=tuple(materialized),
            materialized_file_sizes=materialized_sizes,
            base_index_sha256=(
                _sha256(base_index_path) if export_strategy == "official_base_overlay" else None
            ),
            deployed_index_sha256=(
                _sha256(output_dir / "model.safetensors.index.json")
                if export_strategy == "official_base_overlay"
                else None
            ),
            base_processor_file_sha256=processor_hashes,
        )
        atomic_write_json(output_dir / "deployment-export.json", receipt)
        return receipt
    except BaseException:
        for path in output_dir.iterdir():
            path.unlink()
        output_dir.rmdir()
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    receipt = export_sglang_checkpoint(
        source_checkpoint=args.source_checkpoint,
        base_checkpoint=args.base_checkpoint,
        output_dir=args.output_dir,
    )
    print(receipt.model_dump_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
