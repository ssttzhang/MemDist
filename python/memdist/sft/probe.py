"""Minimal FSDP full-parameter Qwen SFT probe."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import numbers
import os
import random
import re
import shutil
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from memdist.contracts.base import atomic_write_json
from memdist.sft.census import (
    SFTTrajectoryCensus,
    render_policy_decision_token_ids,
    verify_runtime_census,
)
from memdist.sft.native import NativeDecision, NativeTrajectory, tokenize_native
from memdist.sft.records import (
    FullTrajectorySFTRecord,
    chat_template_messages,
    policy_decision_messages,
)
from memdist.sft.runtime_identity import (
    SFTRuntimeBinding,
    configure_qwen35_causal_conv_backend,
    inspect_python_runtime,
    runtime_binding_sha256,
    verify_sft_runtime_binding,
    verify_static_package_identities,
)
from memdist.sft.training_state import (
    training_state_file_manifest,
    validate_training_state_receipt,
)

_TRAINABLE_QWEN_ARCHITECTURES = frozenset(
    {
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
        "Qwen2ForCausalLM",
    }
)

_EMPTY_CACHE_AFTER_DECISION_ENV = "MEMDIST_SFT_EMPTY_CACHE_AFTER_DECISION"
_EMPTY_CACHE_BEFORE_BACKWARD_ENV = "MEMDIST_SFT_EMPTY_CACHE_BEFORE_BACKWARD"
_FSDP_BACKWARD_PREFETCH_ENV = "MEMDIST_SFT_FSDP_BACKWARD_PREFETCH"
_DECISION_LENGTH_ORDER_ENV = "MEMDIST_SFT_DECISION_LENGTH_ORDER"
_PREFIX_REUSE_ENV = "MEMDIST_SFT_PREFIX_REUSE"
_PREFIX_REUSE_MAX_TARGET_TOKENS_ENV = "MEMDIST_SFT_PREFIX_REUSE_MAX_TARGET_TOKENS"
_DISABLE_CUDNN_SDPA_ENV = "MEMDIST_SFT_DISABLE_CUDNN_SDPA"
_ADAM_OFFLOAD_MIN_INPUT_TOKENS_ENV = "MEMDIST_SFT_ADAM_OFFLOAD_MIN_INPUT_TOKENS"
_PROCESS_GROUP_TIMEOUT_SECONDS_ENV = "MEMDIST_SFT_PROCESS_GROUP_TIMEOUT_SECONDS"


def _process_group_timeout(
    environment: Mapping[str, str] | None = None,
) -> timedelta | None:
    """Return an opt-in process-group timeout without changing stock launches."""

    values = os.environ if environment is None else environment
    raw = values.get(_PROCESS_GROUP_TIMEOUT_SECONDS_ENV)
    if raw is None or not raw.strip():
        return None
    try:
        seconds = float(raw)
    except ValueError as error:
        raise ValueError(
            f"{_PROCESS_GROUP_TIMEOUT_SECONDS_ENV} must be a positive number"
        ) from error
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{_PROCESS_GROUP_TIMEOUT_SECONDS_ENV} must be a positive number")
    return timedelta(seconds=seconds)


def _configure_sft_attention_backend(
    *, torch: Any, environment: Mapping[str, str]
) -> dict[str, bool]:
    """Optionally avoid cuDNN SDPA in this trainer process and report actual flags."""
    disable_raw = environment.get(_DISABLE_CUDNN_SDPA_ENV, "0").strip()
    if disable_raw not in {"0", "1"}:
        raise ValueError(f"{_DISABLE_CUDNN_SDPA_ENV} must be 0 or 1")
    cuda = torch.backends.cuda
    if disable_raw == "1":
        cuda.enable_cudnn_sdp(False)
    return {
        "cudnn_sdp_enabled": cuda.cudnn_sdp_enabled(),
        "flash_sdp_enabled": cuda.flash_sdp_enabled(),
        "mem_efficient_sdp_enabled": cuda.mem_efficient_sdp_enabled(),
        "math_sdp_enabled": cuda.math_sdp_enabled(),
    }


def _parameter_storage_dtype(args: argparse.Namespace) -> str:
    """Keep master parameters in the measured recipe's requested precision."""
    value = getattr(args, "parameter_storage_dtype", "bf16")
    if value not in {"bf16", "fp32"}:
        raise ValueError(f"unsupported parameter_storage_dtype: {value!r}")
    return value


def _parameter_storage_torch_dtype(args: argparse.Namespace, *, torch: Any) -> Any:
    return {"bf16": torch.bfloat16, "fp32": torch.float32}[_parameter_storage_dtype(args)]


def _sft_memory_policy(environment: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Resolve opt-in trainer memory controls without changing global defaults."""

    values = os.environ if environment is None else environment
    empty_cache_raw = values.get(_EMPTY_CACHE_AFTER_DECISION_ENV, "0").strip()
    if empty_cache_raw not in {"0", "1"}:
        raise ValueError(f"{_EMPTY_CACHE_AFTER_DECISION_ENV} must be 0 or 1")
    before_backward_raw = values.get(_EMPTY_CACHE_BEFORE_BACKWARD_ENV, "0").strip()
    if before_backward_raw not in {"0", "1"}:
        raise ValueError(f"{_EMPTY_CACHE_BEFORE_BACKWARD_ENV} must be 0 or 1")
    backward_prefetch_raw = values.get(_FSDP_BACKWARD_PREFETCH_ENV, "").strip().lower()
    if backward_prefetch_raw not in {"", "backward_post", "none"}:
        raise ValueError(
            f"{_FSDP_BACKWARD_PREFETCH_ENV} must be unset or backward_post or none"
        )
    policy = {
        "allocator_conf": values.get("PYTORCH_ALLOC_CONF"),
        "empty_cache_after_decision": empty_cache_raw == "1",
        "empty_cache_before_backward": before_backward_raw == "1",
        "fsdp_backward_prefetch": backward_prefetch_raw or "framework_default",
    }
    offload_raw = values.get(_ADAM_OFFLOAD_MIN_INPUT_TOKENS_ENV, "").strip()
    if offload_raw:
        try:
            offload_threshold = int(offload_raw)
        except ValueError as error:
            raise ValueError(f"{_ADAM_OFFLOAD_MIN_INPUT_TOKENS_ENV} must be positive") from error
        if offload_threshold < 1:
            raise ValueError(f"{_ADAM_OFFLOAD_MIN_INPUT_TOKENS_ENV} must be positive")
        policy["adam_offload_min_input_tokens"] = offload_threshold
    return policy


def _empty_cache_after_decision(*, torch: Any, enabled: bool) -> None:
    if enabled:
        torch.cuda.empty_cache()


def _backward_decision(*, loss: Any, torch: Any, empty_cache_before_backward: bool,
                       context: Mapping[str, Any]) -> None:
    """Optionally return unused forward cache before the original backward."""
    if empty_cache_before_backward:
        torch.cuda.empty_cache()
    try:
        loss.backward()
    except Exception:
        if empty_cache_before_backward:
            try:
                free, total = torch.cuda.mem_get_info()
                memory = {
                    "allocated_bytes": int(torch.cuda.memory_allocated()),
                    "reserved_bytes": int(torch.cuda.memory_reserved()),
                    "free_bytes": int(free), "total_bytes": int(total),
                }
            except Exception as diagnostic_error:
                memory = {"diagnostic_error": str(diagnostic_error)}
            with suppress(Exception):
                print(
                    json.dumps({"sft_backward_failure_memory": {**context, **memory}}), flush=True
                )
        raise


def _fsdp_memory_kwargs(
    *, memory_policy: Mapping[str, Any], BackwardPrefetch: Any
) -> dict[str, Any]:
    if memory_policy["fsdp_backward_prefetch"] == "backward_post":
        return {"backward_prefetch": BackwardPrefetch.BACKWARD_POST}
    if memory_policy["fsdp_backward_prefetch"] == "none":
        return {"backward_prefetch": None}
    return {}


def _runtime_acceleration_identity(*, torch: Any, transformers: Any) -> dict[str, Any]:
    def version(distribution: str) -> str | None:
        try:
            return importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            return None

    fla_core = version("fla-core")
    fla_package = version("flash-linear-attention")
    causal_conv = version("causal-conv1d")
    return {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "triton": version("triton"),
        "fla_core": fla_core,
        "flash_linear_attention": fla_package,
        "causal_conv1d": causal_conv,
        "qwen35_fla_available": fla_core is not None and fla_package is not None,
        "qwen35_causal_conv_available": causal_conv is not None,
        "cuda_device_name": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "cuda_device_capability": (
            list(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None
        ),
    }


def _callable_identity(value: Any) -> str:
    if value is None:
        return "<none>"
    module = getattr(value, "__module__", "<unknown>")
    qualname = getattr(value, "__qualname__", type(value).__qualname__)
    return f"{module}.{qualname}"


def _qwen35_acceleration_bindings(
    model: Any, *, expected_layer_indices: Sequence[int]
) -> dict[str, Any]:
    layers = sorted(
        [
            module
            for module in model.modules()
            if type(module).__name__
            in {"Qwen3_5GatedDeltaNet", "Qwen3_5MoeGatedDeltaNet"}
        ],
        key=lambda layer: int(layer.layer_idx),
    )
    observed_indices = tuple(int(layer.layer_idx) for layer in layers)
    expected_indices = tuple(expected_layer_indices)
    if observed_indices != expected_indices or not expected_indices:
        raise RuntimeError(
            f"Qwen3.5 GatedDeltaNet layer indices drifted: {observed_indices} != {expected_indices}"
        )
    # Generated MoE modeling code may use the same GDN kernels as the dense
    # implementation.  Resolve each identity from the live layer first so this
    # remains valid whether Transformers re-exports those callables or inherits
    # them from the dense module.
    expected_causal = layers[0].causal_conv1d_fn
    expected_causal_update = layers[0].causal_conv1d_update
    expected_chunk = layers[0].chunk_gated_delta_rule
    expected_recurrent = layers[0].recurrent_gated_delta_rule
    expected_norm_type = type(layers[0].norm)
    expected_layers = len(expected_indices)
    layer_bindings = [
        {
            "layer_idx": int(layer.layer_idx),
            "causal_conv1d_fn": _callable_identity(layer.causal_conv1d_fn),
            "causal_conv1d_update": _callable_identity(layer.causal_conv1d_update),
            "chunk_gated_delta_rule": _callable_identity(layer.chunk_gated_delta_rule),
            "recurrent_gated_delta_rule": _callable_identity(layer.recurrent_gated_delta_rule),
            "norm": f"{type(layer.norm).__module__}.{type(layer.norm).__qualname__}",
        }
        for layer in layers
    ]
    fast_causal = "causal_conv1d.causal_conv1d_interface.causal_conv1d_fn"
    fast_causal_update = "causal_conv1d.causal_conv1d_interface.causal_conv1d_update"
    fast_chunk = "fla.ops.gated_delta_rule.chunk.chunk_gated_delta_rule"
    fast_recurrent = "fla.ops.gated_delta_rule.fused_recurrent.fused_recurrent_gated_delta_rule"
    fast_norm = "fla.modules.fused_norm_gate.FusedRMSNormGated"
    fallback_causal_update = (
        "transformers.models.qwen3_5.modeling_qwen3_5.torch_causal_conv1d_update"
    )
    fallback_chunk = "transformers.models.qwen3_5.modeling_qwen3_5.torch_chunk_gated_delta_rule"
    fallback_recurrent = (
        "transformers.models.qwen3_5.modeling_qwen3_5.torch_recurrent_gated_delta_rule"
    )
    fallback_norm = "transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5RMSNormGated"
    fast_counts = {
        "causal_conv1d": sum(
            layer.causal_conv1d_fn is expected_causal and expected_causal is not None
            for layer in layers
        ),
        "causal_conv1d_update": sum(
            layer.causal_conv1d_update is expected_causal_update
            and expected_causal_update is not None
            for layer in layers
        ),
        "fla_chunk_gated_delta_rule": sum(
            layer.chunk_gated_delta_rule is expected_chunk
            and expected_chunk is not None
            and _callable_identity(expected_chunk).startswith("fla.")
            for layer in layers
        ),
        "fla_recurrent_gated_delta_rule": sum(
            layer.recurrent_gated_delta_rule is expected_recurrent
            and expected_recurrent is not None
            and _callable_identity(expected_recurrent).startswith("fla.")
            for layer in layers
        ),
        "fla_fused_rmsnorm_gated": sum(
            type(layer.norm) is expected_norm_type
            and expected_norm_type.__module__.startswith("fla.")
            for layer in layers
        ),
    }
    fully_fast = all(count == expected_layers for count in fast_counts.values())
    fully_fallback = (
        all(layer.causal_conv1d_fn is None for layer in layers)
        and all(
            _callable_identity(layer.causal_conv1d_update).startswith("transformers.")
            for layer in layers
        )
        and all(
            _callable_identity(layer.chunk_gated_delta_rule).startswith("transformers.")
            for layer in layers
        )
        and all(
            _callable_identity(layer.recurrent_gated_delta_rule).startswith("transformers.")
            for layer in layers
        )
        and all(type(layer.norm).__module__.startswith("transformers.") for layer in layers)
    )
    fully_fla_only = (
        all(layer.causal_conv1d_fn is None for layer in layers)
        and all(
            _callable_identity(layer.causal_conv1d_update).startswith("transformers.")
            for layer in layers
        )
        and fast_counts["fla_chunk_gated_delta_rule"] == expected_layers
        and fast_counts["fla_recurrent_gated_delta_rule"] == expected_layers
        and fast_counts["fla_fused_rmsnorm_gated"] == expected_layers
    )
    fully_causal_only = (
        fast_counts["causal_conv1d"] == expected_layers
        and fast_counts["causal_conv1d_update"] == expected_layers
        and all(
            _callable_identity(layer.chunk_gated_delta_rule).startswith("transformers.")
            for layer in layers
        )
        and all(
            _callable_identity(layer.recurrent_gated_delta_rule).startswith("transformers.")
            for layer in layers
        )
        and all(type(layer.norm).__module__.startswith("transformers.") for layer in layers)
    )
    if fully_fast:
        mode = "fastpath"
    elif fully_fla_only:
        mode = "fla_only"
    elif fully_causal_only:
        mode = "causal_only"
    elif fully_fallback:
        mode = "fallback"
    else:
        mode = "mixed"
    return {
        "gated_delta_net_layers": expected_layers,
        "layer_indices": list(observed_indices),
        "mode": mode,
        "fast_layer_counts": fast_counts,
        "expected_fast_identities": {
            "causal_conv1d_fn": fast_causal,
            "causal_conv1d_update": fast_causal_update,
            "chunk_gated_delta_rule": fast_chunk,
            "recurrent_gated_delta_rule": fast_recurrent,
            "norm": fast_norm,
        },
        "expected_fallback_identities": {
            "causal_conv1d_fn": "<none>",
            "causal_conv1d_update": fallback_causal_update,
            "chunk_gated_delta_rule": fallback_chunk,
            "recurrent_gated_delta_rule": fallback_recurrent,
            "norm": fallback_norm,
        },
        "layers": layer_bindings,
    }


def _validate_qwen35_training_architecture(architectures: Sequence[str]) -> tuple[str, ...]:
    """Accept both the upstream wrapper and the saved text-only SFT identity."""

    normalized = tuple(architectures)
    if len(normalized) != 1 or normalized[0] not in _TRAINABLE_QWEN_ARCHITECTURES:
        raise ValueError(f"unexpected model architecture: {normalized}")
    return normalized


def _qwen35_text_config(config: Any) -> Any:
    """Return the decoder config for flat and multimodal Qwen3.5 configs."""

    return getattr(config, "text_config", None) or config


def _allowed_reload_parameter_counts(*, training_parameters: int, config: Any) -> frozenset[int]:
    """Allow equivalent tied-embedding representations after HF reload.

    FSDP's full state dict contains both ``embed_tokens.weight`` and
    ``lm_head.weight``. ``from_pretrained`` may expose them as two Parameters
    or as one tied Parameter, while representing the same serialized weights.
    """

    allowed = {training_parameters}
    if bool(getattr(config, "tie_word_embeddings", False)):
        vocabulary = getattr(config, "vocab_size", None)
        hidden = getattr(config, "hidden_size", None)
        if isinstance(vocabulary, int) and isinstance(hidden, int):
            tied_elements = vocabulary * hidden
            if 0 < tied_elements < training_parameters:
                allowed.add(training_parameters - tied_elements)
            if tied_elements > 0:
                allowed.add(training_parameters + tied_elements)
    return frozenset(allowed)


def _flat_token_ids(value: Any) -> list[int]:
    """Normalize supported Transformers chat-template return containers."""

    if isinstance(value, Mapping):
        if "input_ids" not in value:
            raise ValueError("tokenizer mapping has no input_ids")
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and len(value) == 1
        and isinstance(value[0], Sequence)
        and not isinstance(value[0], (str, bytes))
    ):
        value = value[0]
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"unsupported tokenizer output container: {type(value).__name__}")
    if not all(isinstance(token, numbers.Integral) for token in value):
        raise ValueError("tokenizer input_ids are not a flat integer sequence")
    return [int(token) for token in value]


def _read_records(path: Path) -> list[FullTrajectorySFTRecord | NativeTrajectory]:
    # Split only on ASCII LF: model strings may contain Unicode line separators.
    lines = [line for line in path.read_bytes().split(b"\n") if line.strip()]
    if not lines:
        raise ValueError("SFT probe dataset is empty")
    documents = [json.loads(line) for line in lines]
    native = [
        document.get("schema_version") == "native_policy_decision/v1" for document in documents
    ]
    if any(native):
        if not all(native):
            raise ValueError(
                "native and serialized-history records need separate training datasets"
            )
        grouped: dict[tuple[str, str], list[NativeDecision]] = {}
        for document in documents:
            decision = NativeDecision.model_validate(document)
            key = (decision.source_run_id, decision.source_episode_id)
            grouped.setdefault(key, []).append(decision)
        return [NativeTrajectory(decisions=tuple(decisions)) for decisions in grouped.values()]
    return [FullTrajectorySFTRecord.model_validate(document) for document in documents]


def _find_subsequence(sequence: Sequence[int], needle: Sequence[int], start: int) -> int:
    if not needle:
        raise ValueError("token boundary marker is empty")
    stop = len(sequence) - len(needle) + 1
    for position in range(start, max(start, stop)):
        if list(sequence[position : position + len(needle)]) == list(needle):
            return position
    return -1


def _assistant_only_labels(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    full_ids: list[int],
    *,
    target_last_assistant_only: bool = False,
) -> tuple[list[int], int]:
    """Mask a rendered Qwen conversation using its reserved role boundaries."""

    reserved_markers = ("<|im_start|>", "<|im_end|>")
    for message in messages:
        content = message.get("content")
        if isinstance(content, str) and any(marker in content for marker in reserved_markers):
            raise ValueError("message content contains a reserved Qwen chat boundary marker")

    header_ids = _flat_token_ids(
        tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    )
    end_ids = _flat_token_ids(tokenizer.encode("<|im_end|>\n", add_special_tokens=False))
    thinking_off_ids = _flat_token_ids(
        tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    )
    expected_segments = sum(message.get("role") == "assistant" for message in messages)
    labels = [-100] * len(full_ids)
    assistant_tokens = 0
    cursor = 0
    segments = 0
    segment_ranges: list[tuple[int, int]] = []
    while True:
        header = _find_subsequence(full_ids, header_ids, cursor)
        if header < 0:
            break
        response_start = header + len(header_ids)
        end = _find_subsequence(full_ids, end_ids, response_start)
        if end < 0:
            raise ValueError("assistant segment has no closing Qwen chat boundary")
        content_start = response_start
        if full_ids[content_start : content_start + len(thinking_off_ids)] == thinking_off_ids:
            content_start += len(thinking_off_ids)
        segment_stop = end + len(end_ids)
        segment_ranges.append((content_start, segment_stop))
        segments += 1
        cursor = segment_stop
    if segments != expected_segments:
        raise ValueError(
            "rendered assistant segment count mismatch: "
            f"expected {expected_segments}, got {segments}"
        )
    selected_ranges = segment_ranges[-1:] if target_last_assistant_only else segment_ranges
    for content_start, segment_stop in selected_ranges:
        for position in range(content_start, segment_stop):
            labels[position] = full_ids[position]
            assistant_tokens += 1
    return labels, assistant_tokens


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _tokenize_trajectory(
    tokenizer: Any, record: FullTrajectorySFTRecord | NativeTrajectory, max_length: int
) -> dict[str, Any]:
    if isinstance(record, NativeTrajectory):
        native_decisions = [
            tokenize_native(tokenizer, decision, max_length=max_length)
            for decision in record.decisions
        ]
        return {
            "decisions": native_decisions,
            "sequence_tokens": max(item["sequence_tokens"] for item in native_decisions),
            "assistant_tokens": sum(item["assistant_tokens"] for item in native_decisions),
        }
    contexts = policy_decision_messages(record)
    rendered = render_policy_decision_token_ids(tokenizer, record)
    decisions: list[dict[str, Any]] = []
    for decision_index, (messages, full_ids) in enumerate(
        zip(contexts, rendered, strict=True), start=1
    ):
        if len(full_ids) > max_length:
            raise ValueError(
                f"record {record.record_id} decision {decision_index} has {len(full_ids)} "
                f"tokens, above max_length={max_length}; the probe refuses to truncate "
                "online policy contexts"
            )
        message_dicts = chat_template_messages(messages)
        labels, assistant_tokens = _assistant_only_labels(
            tokenizer,
            message_dicts,
            full_ids,
            target_last_assistant_only=True,
        )
        if assistant_tokens == 0:
            raise ValueError(
                f"record {record.record_id} decision {decision_index} has no assistant loss tokens"
            )
        decisions.append(
            {
                "input_ids": full_ids,
                "labels": labels,
                "sequence_tokens": len(full_ids),
                "assistant_tokens": assistant_tokens,
            }
        )
    return {
        "decisions": decisions,
        "sequence_tokens": max(item["sequence_tokens"] for item in decisions),
        "assistant_tokens": sum(item["assistant_tokens"] for item in decisions),
    }


def _collate_decisions(
    samples: Sequence[dict[str, Any]],
    *,
    active: Sequence[bool],
    pad_token_id: int,
    torch: Any,
) -> dict[str, Any]:
    """Right-pad one synchronized decision micro-batch.

    Inactive rows still contain a real decision input so every FSDP rank
    executes the same number and order of collective-bearing model calls.
    Rank-local activation shapes may differ.  Inactive labels are fully
    masked, making their contribution a differentiable zero.
    """

    if not samples or len(samples) != len(active):
        raise ValueError("decision micro-batch samples/active flags must be nonempty and aligned")
    max_tokens = max(len(sample["input_ids"]) for sample in samples)
    batch_size = len(samples)
    input_ids = torch.full((batch_size, max_tokens), pad_token_id, dtype=torch.long)
    labels = torch.full((batch_size, max_tokens), -100, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_tokens), dtype=torch.long)
    for row, (sample, row_active) in enumerate(zip(samples, active, strict=True)):
        tokens = len(sample["input_ids"])
        if tokens <= 1 or len(sample["labels"]) != tokens:
            raise ValueError("decision input_ids/labels must have one aligned causal sequence")
        input_ids[row, :tokens] = torch.tensor(sample["input_ids"], dtype=torch.long)
        attention_mask[row, :tokens] = 1
        if row_active:
            labels[row, :tokens] = torch.tensor(sample["labels"], dtype=torch.long)
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def _collate(sample: dict[str, Any], torch: Any) -> dict[str, Any]:
    """Backward-compatible single-decision collation used by focused tests."""

    return _collate_decisions([sample], active=[True], pad_token_id=0, torch=torch)


def _step_decisions_by_rank(
    tokenized: Sequence[dict[str, Any]],
    *,
    order: Sequence[int],
    step_in_epoch: int,
    world_size: int,
    rebalance: bool,
    length_aware: bool = False,
) -> tuple[tuple[dict[str, Any], ...], ...]:
    """Return the exact decisions for one optimizer step, partitioned by rank.

    The source trajectories and their epoch order are unchanged.  With
    ``rebalance=True``, the old synchronized execution order (decision slot,
    then source rank) is distributed round-robin across ranks.  With the
    opt-in ``length_aware=True``, that same step-local multiset is first sorted
    stably by descending sequence length.  Both modes change only which rank
    executes a decision inside the same optimizer step.
    """

    if world_size <= 0 or step_in_epoch < 0:
        raise ValueError("step decision schedule requires positive world size and step")
    start = step_in_epoch * world_size
    source_indices = order[start : start + world_size]
    trajectories = [tokenized[index]["decisions"] for index in source_indices]
    if not rebalance:
        if length_aware:
            raise ValueError("length-aware order requires intra-step decision rebalance")
        legacy = [tuple(decisions) for decisions in trajectories]
        legacy.extend([()] * (world_size - len(legacy)))
        return tuple(legacy)

    step_decisions: list[dict[str, Any]] = []
    max_decisions = max((len(decisions) for decisions in trajectories), default=0)
    for decision_index in range(max_decisions):
        for decisions in trajectories:
            if decision_index < len(decisions):
                step_decisions.append(decisions[decision_index])
    if length_aware:
        step_decisions.sort(key=lambda decision: int(decision["sequence_tokens"]), reverse=True)
    scheduled: list[list[dict[str, Any]]] = [[] for _ in range(world_size)]
    for cursor, decision in enumerate(step_decisions):
        scheduled[cursor % world_size].append(decision)
    return tuple(tuple(decisions) for decisions in scheduled)


def _training_has_active_dropout(*, model: Any, config: Any, torch: Any) -> bool:
    """Detect dropout that makes cross-rank decision reassignment non-equivalent.

    Qwen attention dropout is commonly functional rather than an ``nn.Dropout``
    module, so inspect both live modules and every dropout-named config value.
    Unknown stochastic layers remain outside this narrow equivalence claim.
    """

    dropout_base = torch.nn.modules.dropout._DropoutNd
    if any(
        isinstance(module, dropout_base) and float(module.p) > 0.0 for module in model.modules()
    ):
        return True

    def config_has_dropout(value: Any, *, key: str = "") -> bool:
        if isinstance(value, Mapping):
            return any(
                config_has_dropout(child, key=str(child_key)) for child_key, child in value.items()
            )
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return any(config_has_dropout(child, key=key) for child in value)
        return "dropout" in key.lower() and isinstance(value, numbers.Real) and value > 0

    config_dict = config.to_dict() if hasattr(config, "to_dict") else config
    return config_has_dropout(config_dict)


def _selective_assistant_token_loss(
    *, model: Any, batch: dict[str, Any], torch: Any, active: bool
) -> tuple[Any, int]:
    """Compute exact assistant-only causal CE without materializing dense logits.

    Qwen's Tensor ``logits_to_keep`` indexes the sequence dimension before the
    LM head.  Causal label ``labels[:, token_position]`` is predicted by hidden
    state ``token_position - 1``, hence the positions below are indices into
    ``labels[:, 1:]`` and directly index the corresponding prediction states.

    Inactive distributed ranks still execute the same model and LM-head graph
    with an empty position tensor.  Their differentiable zero participates in
    FSDP collectives without adding tokens to the global objective.
    """

    labels = batch["labels"]
    if labels.ndim != 2 or labels.shape[0] <= 0:
        raise ValueError("selective assistant loss requires a nonempty decision batch")
    shift_labels = labels[:, 1:]
    if active:
        # Qwen applies one Tensor logits_to_keep position set to every row.
        # The union retains every supervised causal position; row-specific
        # targets remain masked by ignore_index below.
        positions = torch.nonzero(shift_labels.ne(-100).any(dim=0), as_tuple=False).flatten()
    else:
        positions = torch.empty(0, dtype=torch.long, device=labels.device)
    local_tokens = int(shift_labels.ne(-100).sum()) if active else 0
    if active and local_tokens <= 0:
        raise RuntimeError("active training decision batch has no causal assistant tokens")
    if not active and bool(shift_labels.ne(-100).any()):
        raise RuntimeError("inactive training decision batch contains supervised tokens")

    output = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        logits_to_keep=positions,
    )
    logits = output.logits
    expected_shape = (labels.shape[0], positions.numel())
    if tuple(logits.shape[:2]) != expected_shape:
        raise RuntimeError(
            "model did not honor Tensor logits_to_keep: "
            f"expected leading shape {expected_shape}, got {tuple(logits.shape[:2])}"
        )
    if local_tokens:
        selected_labels = shift_labels[:, positions]
        token_loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            selected_labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
    else:
        token_loss = logits.sum() * 0.0
    return token_loss, local_tokens


def _epoch_order(*, records: int, epoch: int, seed: int) -> list[int]:
    order = list(range(records))
    random.Random(seed + epoch).shuffle(order)
    return order


def _learning_rate_multiplier(
    *, step: int, total_steps: int, warmup_steps: int, scheduler: str
) -> float:
    completed = step + 1
    if warmup_steps and completed <= warmup_steps:
        return completed / warmup_steps
    if scheduler == "constant":
        return 1.0
    if scheduler != "cosine":
        raise ValueError(f"unsupported learning-rate scheduler: {scheduler}")
    decay_steps = total_steps - warmup_steps
    if decay_steps <= 0:
        return 1.0
    progress = (completed - warmup_steps) / decay_steps
    return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))


def _validation_metrics(
    *,
    model: Any,
    samples: list[dict[str, Any]],
    torch: Any,
    world_size: int,
    local_rank: int,
    distributed: bool,
) -> dict[str, Any]:
    """Evaluate one deterministic, equally-sharded validation pass in-place."""

    model.eval()
    # loss_sum, tokens, record_mean_sum, record_mean_sq_sum, records for
    # full-assistant and Action-only masks respectively.
    totals = torch.zeros(10, dtype=torch.float64, device="cuda")
    dummy_decision = min(
        (decision for sample in samples for decision in sample["decisions"]),
        key=lambda decision: len(decision["input_ids"]),
    )
    slots = math.ceil(len(samples) / world_size)
    for slot in range(slots):
        index = slot * world_size + local_rank
        active = index < len(samples)
        sample = samples[index if active else 0]
        local_decisions = len(sample["decisions"]) if active else 0
        decision_slots = torch.tensor(local_decisions, dtype=torch.int64, device="cuda")
        if distributed:
            torch.distributed.all_reduce(decision_slots, op=torch.distributed.ReduceOp.MAX)
        record_loss = [0.0, 0.0]
        record_tokens = [0, 0]
        for decision_index in range(int(decision_slots.item())):
            decision_active = active and decision_index < local_decisions
            decision = sample["decisions"][decision_index] if decision_active else dummy_decision
            input_ids = torch.tensor([decision["input_ids"]], dtype=torch.long, device="cuda")
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(input_ids=input_ids, use_cache=False).logits[0, :-1, :]
            if decision_active:
                for metric_index, label_key in enumerate(("full_labels", "action_labels")):
                    labels = torch.tensor(decision[label_key][1:], dtype=torch.long, device="cuda")
                    mask = labels.ne(-100)
                    tokens = int(mask.sum())
                    if tokens <= 0:
                        if label_key == "action_labels":
                            continue
                        raise RuntimeError("validation decision has no full-assistant tokens")
                    loss_sum = torch.nn.functional.cross_entropy(
                        logits[mask], labels[mask], reduction="sum"
                    ).double()
                    record_loss[metric_index] += float(loss_sum.item())
                    record_tokens[metric_index] += tokens
            del input_ids, logits
        if active:
            for metric_index, offset in enumerate((0, 5)):
                tokens = record_tokens[metric_index]
                if tokens <= 0:
                    if offset == 5:
                        continue
                    raise RuntimeError("validation trajectory has no full-assistant tokens")
                loss_sum = record_loss[metric_index]
                mean = loss_sum / tokens
                totals[offset] += loss_sum
                totals[offset + 1] += tokens
                totals[offset + 2] += mean
                totals[offset + 3] += mean * mean
                totals[offset + 4] += 1
    if distributed:
        torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
    model.train()

    def summarize(offset: int) -> dict[str, float | int]:
        records = int(totals[offset + 4].item())
        tokens = int(totals[offset + 1].item())
        if not records or not tokens:
            raise RuntimeError("validation metric has no eligible records or tokens")
        macro = float((totals[offset + 2] / records).item())
        variance = max(
            float((totals[offset + 3] / records).item()) - macro * macro,
            0.0,
        )
        return {
            "records": records,
            "tokens": tokens,
            "token_weighted_nll": float((totals[offset] / tokens).item()),
            "macro_record_nll": macro,
            "macro_record_se": math.sqrt(variance / max(records - 1, 1)),
        }

    return {"full": summarize(0), "action": summarize(5)}


def _plateau_decision(
    *,
    raw_best_nll: float | None,
    patience_anchor_nll: float | None,
    current_nll: float,
    relative_min_improvement: float,
) -> tuple[bool, bool, float]:
    """Classify a raw NLL minimum and whether it meaningfully resets patience."""

    if raw_best_nll is None or patience_anchor_nll is None:
        return True, True, 1.0
    raw_improvement = raw_best_nll - current_nll
    relative_improvement = (patience_anchor_nll - current_nll) / max(
        abs(patience_anchor_nll), 1e-12
    )
    raw_best = raw_improvement > 0.0
    meaningful = raw_best and relative_improvement >= relative_min_improvement
    return raw_best, meaningful, relative_improvement


def _save_checkpoint(
    *,
    model: Any,
    tokenizer: Any,
    destination: Path,
    distributed: bool,
    is_primary: bool,
    FullyShardedDataParallel: Any,
    FullStateDictConfig: Any,
    StateDictType: Any,
    torch: Any,
) -> dict[str, Any] | None:
    """Atomically replace one local selected checkpoint without reloading it."""

    staging = destination.with_name(f".{destination.name}.staging")
    previous = destination.with_name(f".{destination.name}.previous")
    if is_primary:
        if staging.exists():
            shutil.rmtree(staging)
        if previous.exists():
            shutil.rmtree(previous)
    if distributed:
        torch.distributed.barrier()
        state_config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FullyShardedDataParallel.state_dict_type(
            model, StateDictType.FULL_STATE_DICT, state_config
        ):
            state_dict = model.state_dict()
        if is_primary:
            model.module.save_pretrained(
                staging,
                state_dict=state_dict,
                safe_serialization=True,
                max_shard_size="5GB",
            )
            del state_dict
    elif is_primary:
        model.save_pretrained(staging, safe_serialization=True, max_shard_size="5GB")
    receipt: dict[str, Any] | None = None
    if is_primary:
        tokenizer.save_pretrained(staging)
        if destination.exists():
            destination.rename(previous)
        staging.rename(destination)
        checkpoint_saved_at = datetime.now(UTC).isoformat()
        # Record the wall clock immediately after the checkpoint becomes the
        # complete, atomically selected destination.  In particular this is
        # deliberately before the later Hugging Face reload verification so
        # campaign checkpoint timing cannot accidentally use validation time.
        receipt = {
            "schema": "memdist_sft_checkpoint_save/v1",
            "checkpoint": str(destination),
            "checkpoint_saved_at": checkpoint_saved_at,
            "files": [
                {
                    "path": str(path.relative_to(destination)),
                    "size_bytes": path.stat().st_size,
                }
                for path in sorted(destination.rglob("*"))
                if path.is_file()
            ],
        }
        atomic_write_json(destination / "checkpoint-save-receipt.json", receipt)
        if previous.exists():
            shutil.rmtree(previous)
    if distributed:
        torch.distributed.barrier()
    return receipt


@contextmanager
def _checkpoint_process_group(torch: Any, *, distributed: bool) -> Iterator[Any]:
    """Keep DCP's Python metadata collectives off the model's NCCL group."""

    if not distributed:
        yield None
        return
    timeout = _process_group_timeout()
    kwargs: dict[str, Any] = {"backend": "gloo"}
    if timeout is not None:
        kwargs["timeout"] = timeout
    group = torch.distributed.new_group(**kwargs)
    try:
        yield group
    finally:
        torch.distributed.destroy_process_group(group)


def _training_state_dict(
    state_dict_module: Any, model: Any, optimizer: Any, *, cpu_offload: bool
) -> tuple[dict[str, Any], dict[str, Any]]:
    if cpu_offload:
        options = state_dict_module.StateDictOptions(cpu_offload=True)
        return state_dict_module.get_state_dict(model, optimizer, options=options)
    return state_dict_module.get_state_dict(model, optimizer)


def _save_training_state(
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    destination: Path,
    torch: Any,
    distributed: bool,
    is_primary: bool,
    local_rank: int,
    global_completed_epochs: int,
    global_completed_steps: int,
    global_total_epochs: int,
    global_total_steps: int,
    runtime_binding_sha256: str | None = None,
    causal_conv_backend: str = "auto",
    cpu_offload: bool = False,
) -> dict[str, Any] | None:
    """Save sharded model/optimizer plus scheduler and per-rank RNG state."""

    dcp = importlib.import_module("torch.distributed.checkpoint")
    state_dict_module = importlib.import_module("torch.distributed.checkpoint.state_dict")
    Stateful = importlib.import_module("torch.distributed.checkpoint.stateful").Stateful

    class AppState(Stateful):
        def state_dict(self) -> dict[str, Any]:
            model_state, optimizer_state = _training_state_dict(
                state_dict_module, model, optimizer, cpu_offload=cpu_offload
            )
            return {"model": model_state, "optimizer": optimizer_state}

        def load_state_dict(self, state_dict: dict[str, Any]) -> None:
            state_dict_module.set_state_dict(
                model,
                optimizer,
                model_state_dict=state_dict["model"],
                optim_state_dict=state_dict["optimizer"],
            )

    staging = destination.with_name(f".{destination.name}.staging")
    if is_primary:
        if staging.exists():
            shutil.rmtree(staging)
        if destination.exists():
            raise ValueError(f"training state already exists: {destination}")
        staging.mkdir(parents=True)
    if distributed:
        torch.distributed.barrier()
    with _checkpoint_process_group(torch, distributed=distributed) as checkpoint_group:
        dcp.save(
            {"app": AppState()}, checkpoint_id=str(staging / "dcp"),
            process_group=checkpoint_group,
        )
    rank_state = {
        "schema": (
            "memdist_sft_rank_state/v3"
            if causal_conv_backend != "auto"
            else (
                "memdist_sft_rank_state/v2"
                if runtime_binding_sha256 is not None
                else "memdist_sft_rank_state/v1"
            )
        ),
        "rank": local_rank,
        "scheduler": scheduler.state_dict(),
        "python_rng_state": random.getstate(),
        "cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state(),
        "global_completed_epochs": global_completed_epochs,
        "global_completed_steps": global_completed_steps,
        "global_total_epochs": global_total_epochs,
        "global_total_steps": global_total_steps,
        "sft_runtime_binding_sha256": runtime_binding_sha256,
        "sft_causal_conv_backend": causal_conv_backend,
    }
    if runtime_binding_sha256 is None:
        rank_state.pop("sft_runtime_binding_sha256")
    if causal_conv_backend == "auto":
        rank_state.pop("sft_causal_conv_backend")
    rank_path = staging / f"rank-{local_rank:02d}.pt"
    temporary_rank = rank_path.with_suffix(".pt.tmp")
    torch.save(rank_state, temporary_rank)
    os.replace(temporary_rank, rank_path)
    if distributed:
        torch.distributed.barrier()
    receipt: dict[str, Any] | None = None
    if is_primary:
        files = training_state_file_manifest(staging)
        receipt = {
            "schema": (
                "memdist_sft_training_state/v3"
                if causal_conv_backend != "auto"
                else (
                    "memdist_sft_training_state/v2"
                    if runtime_binding_sha256 is not None
                    else "memdist_sft_training_state/v1"
                )
            ),
            "world_size": int(os.environ.get("WORLD_SIZE", "1")),
            "global_completed_epochs": global_completed_epochs,
            "global_completed_steps": global_completed_steps,
            "global_total_epochs": global_total_epochs,
            "global_total_steps": global_total_steps,
            "sft_runtime_binding_sha256": runtime_binding_sha256,
            "sft_causal_conv_backend": causal_conv_backend,
            "files": files,
        }
        if runtime_binding_sha256 is None:
            receipt.pop("sft_runtime_binding_sha256")
        if causal_conv_backend == "auto":
            receipt.pop("sft_causal_conv_backend")
        atomic_write_json(staging / "training-state-receipt.json", receipt)
        staging.rename(destination)
    if distributed:
        torch.distributed.barrier()
    return receipt


def _load_training_state(
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    source: Path,
    torch: Any,
    distributed: bool,
    is_primary: bool,
    local_rank: int,
    expected_start_epoch: int,
    expected_start_step: int,
    global_total_epochs: int,
    global_total_steps: int,
    runtime_binding_sha256: str | None = None,
    causal_conv_backend: str = "auto",
    cpu_offload: bool = False,
) -> dict[str, Any]:
    """Verify and restore one prior FSDP/optimizer/scheduler boundary."""

    receipt: dict[str, Any] = {}
    valid = False
    if is_primary:
        try:
            receipt = validate_training_state_receipt(
                source,
                world_size=int(os.environ.get("WORLD_SIZE", "1")),
                global_completed_epochs=expected_start_epoch,
                global_completed_steps=expected_start_step,
                global_total_epochs=global_total_epochs,
                global_total_steps=global_total_steps,
                runtime_binding_sha256=runtime_binding_sha256,
                causal_conv_backend=causal_conv_backend,
            )
            valid = True
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            valid = False
    if distributed:
        verdict = torch.tensor(int(valid), dtype=torch.int64, device="cuda")
        torch.distributed.broadcast(verdict, src=0)
        valid = bool(int(verdict))
    if not valid:
        raise ValueError("resume training state differs from the frozen continuation")

    rank_state: dict[str, Any] = {}
    rank_valid = False
    expected_rank_schema = (
        "memdist_sft_rank_state/v3"
        if causal_conv_backend != "auto"
        else (
            "memdist_sft_rank_state/v2"
            if runtime_binding_sha256 is not None
            else "memdist_sft_rank_state/v1"
        )
    )
    expected_rank_keys = {
        "schema",
        "rank",
        "scheduler",
        "python_rng_state",
        "cpu_rng_state",
        "cuda_rng_state",
        "global_completed_epochs",
        "global_completed_steps",
        "global_total_epochs",
        "global_total_steps",
    }
    if runtime_binding_sha256 is not None:
        expected_rank_keys.add("sft_runtime_binding_sha256")
    if causal_conv_backend != "auto":
        expected_rank_keys.add("sft_causal_conv_backend")
    try:
        observed_rank_state = torch.load(
            source / f"rank-{local_rank:02d}.pt",
            map_location="cpu",
            weights_only=True,
        )
        if isinstance(observed_rank_state, dict):
            rank_state = observed_rank_state
            rank_valid = (
                set(rank_state) == expected_rank_keys
                and rank_state.get("schema") == expected_rank_schema
                and rank_state.get("sft_runtime_binding_sha256") == runtime_binding_sha256
                and rank_state.get("sft_causal_conv_backend", "auto")
                == causal_conv_backend
                and rank_state.get("rank") == local_rank
                and rank_state.get("global_completed_epochs") == expected_start_epoch
                and rank_state.get("global_completed_steps") == expected_start_step
                and rank_state.get("global_total_epochs") == global_total_epochs
                and rank_state.get("global_total_steps") == global_total_steps
                and isinstance(rank_state.get("scheduler"), dict)
            )
    # Every deserialization failure must still participate in the collective
    # verdict; otherwise one corrupt rank file can strand the other ranks.
    except Exception:
        rank_valid = False
    if distributed:
        rank_verdict = torch.tensor(int(rank_valid), dtype=torch.int64, device="cuda")
        torch.distributed.all_reduce(rank_verdict, op=torch.distributed.ReduceOp.MIN)
        rank_valid = bool(int(rank_verdict))
    if not rank_valid:
        raise ValueError("rank continuation state differs from the frozen boundary")

    dcp = importlib.import_module("torch.distributed.checkpoint")
    state_dict_module = importlib.import_module("torch.distributed.checkpoint.state_dict")
    Stateful = importlib.import_module("torch.distributed.checkpoint.stateful").Stateful

    class AppState(Stateful):
        def state_dict(self) -> dict[str, Any]:
            model_state, optimizer_state = _training_state_dict(
                state_dict_module, model, optimizer, cpu_offload=cpu_offload
            )
            return {"model": model_state, "optimizer": optimizer_state}

        def load_state_dict(self, state_dict: dict[str, Any]) -> None:
            state_dict_module.set_state_dict(
                model,
                optimizer,
                model_state_dict=state_dict["model"],
                optim_state_dict=state_dict["optimizer"],
            )

    with _checkpoint_process_group(torch, distributed=distributed) as checkpoint_group:
        dcp.load(
            {"app": AppState()}, checkpoint_id=str(source / "dcp"),
            process_group=checkpoint_group,
        )
    scheduler.load_state_dict(rank_state["scheduler"])
    random.setstate(rank_state["python_rng_state"])
    torch.set_rng_state(rank_state["cpu_rng_state"])
    torch.cuda.set_rng_state(rank_state["cuda_rng_state"])
    return receipt


def run(args: argparse.Namespace) -> int:
    memory_policy = _sft_memory_policy()
    torch = importlib.import_module("torch")
    attention_backend = _configure_sft_attention_backend(
        torch=torch, environment=os.environ
    )
    dist = importlib.import_module("torch.distributed")
    transformers = importlib.import_module("transformers")
    AutoConfig = transformers.AutoConfig
    AutoModelForCausalLM = transformers.AutoModelForCausalLM
    AutoTokenizer = transformers.AutoTokenizer

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    expected_world_size = int(os.environ.get("MEMDIST_EXPECTED_WORLD_SIZE", str(world_size)))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        torch.cuda.set_device(local_rank)
        init_kwargs: dict[str, Any] = {
            "backend": "nccl",
            "device_id": torch.device("cuda", local_rank),
        }
        timeout = _process_group_timeout()
        if timeout is not None:
            init_kwargs["timeout"] = timeout
        dist.init_process_group(**init_kwargs)
    is_primary = local_rank == 0
    sealed_runtime: SFTRuntimeBinding | None = None
    sealed_runtime_hash: str | None = None
    if args.sft_runtime_binding is not None:
        sealed_runtime = SFTRuntimeBinding.model_validate_json(
            args.sft_runtime_binding.read_text(encoding="utf-8")
        )
        sealed_runtime_hash = runtime_binding_sha256(sealed_runtime)
        runtime_launch_valid = not (
            sealed_runtime_hash != args.expected_sft_runtime_binding_sha256
            or sealed_runtime.world_size != expected_world_size
            or (not args.dry_run and world_size != expected_world_size)
            or (not args.dry_run and sealed_runtime.world_size != world_size)
            or sealed_runtime.decision_microbatch_size != args.decision_microbatch_size
            or inspect_python_runtime() != sealed_runtime.python
            or not torch.cuda.get_device_name(local_rank)
            .strip()
            .endswith(sealed_runtime.device_model)
            or "sm{}{}".format(*torch.cuda.get_device_capability(local_rank))
            != sealed_runtime.compute_capability
        )
        if distributed:
            runtime_verdict = torch.tensor(
                int(runtime_launch_valid), dtype=torch.int64, device="cuda"
            )
            dist.all_reduce(runtime_verdict, op=dist.ReduceOp.MIN)
            runtime_launch_valid = bool(int(runtime_verdict))
        if not runtime_launch_valid:
            raise ValueError("trainer launch differs from the sealed SFT runtime")
        verify_static_package_identities(sealed_runtime.packages)
    records = _read_records(args.train_data)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    pad_token_id = tokenizer.pad_token_id
    if not isinstance(pad_token_id, int) or pad_token_id < 0:
        raise ValueError("Qwen tokenizer must define a nonnegative pad_token_id")
    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    census_binding: dict[str, Any] | None = None
    if args.trajectory_census is not None:
        legacy_records = [
            record for record in records if isinstance(record, FullTrajectorySFTRecord)
        ]
        if len(legacy_records) != len(records):
            raise ValueError("the legacy trajectory census cannot validate native tool records")
        census = SFTTrajectoryCensus.model_validate_json(
            args.trajectory_census.read_text(encoding="utf-8")
        )
        if args.max_length != census.max_length:
            raise ValueError(
                f"trainer max_length={args.max_length} differs from "
                f"sealed census max_length={census.max_length}"
            )
        census_binding = verify_runtime_census(
            census=census,
            census_file=args.trajectory_census,
            dataset=args.train_data,
            records=legacy_records,
            tokenizer=tokenizer,
            model_config=config.to_dict(),
        )
    tokenized = [_tokenize_trajectory(tokenizer, record, args.max_length) for record in records]
    validation_records: list[FullTrajectorySFTRecord] = []
    validation_samples: list[dict[str, Any]] = []
    if args.validation_data is not None:
        # Local import avoids coupling the standalone loss validator back into
        # the training module during import-time unit tests.
        from memdist.sft.loss_validation import _tokenize as tokenize_validation

        loaded_validation = _read_records(args.validation_data)
        validation_records = [
            record for record in loaded_validation if isinstance(record, FullTrajectorySFTRecord)
        ]
        if len(validation_records) != len(loaded_validation):
            raise ValueError("the legacy token-loss validator does not accept native tool records")
        validation_samples = [
            tokenize_validation(tokenizer, record, args.max_length) for record in validation_records
        ]
    architecture = _validate_qwen35_training_architecture(config.architectures or ())
    acceleration_identity = _runtime_acceleration_identity(torch=torch, transformers=transformers)
    stats = {
        "records": len(records),
        "policy_decisions": [len(sample["decisions"]) for sample in tokenized],
        "sequence_tokens": [sample["sequence_tokens"] for sample in tokenized],
        "assistant_tokens": [sample["assistant_tokens"] for sample in tokenized],
        "validation_records": len(validation_samples),
    }
    dummy_decision = min(
        (decision for sample in tokenized for decision in sample["decisions"]),
        key=lambda decision: int(decision["sequence_tokens"]),
    )
    schedule_world_size = expected_world_size if args.dry_run else world_size
    steps_per_epoch = math.ceil(len(tokenized) / schedule_world_size)
    global_total_epochs = args.global_total_epochs or args.training_epochs
    global_total_steps = (
        global_total_epochs * steps_per_epoch if global_total_epochs is not None else args.max_steps
    )
    global_start_step = args.start_epoch * steps_per_epoch
    if args.training_epochs is not None:
        expected_steps = args.training_epochs * steps_per_epoch
        if args.max_steps != expected_steps:
            raise ValueError(
                f"exact epoch schedule requires max_steps={expected_steps}, got {args.max_steps}"
            )
        if (
            global_total_epochs is None
            or args.start_epoch + args.training_epochs > global_total_epochs
        ):
            raise ValueError("training block exceeds the pre-registered global schedule")
    if (args.start_epoch == 0) != (args.resume_training_state is None):
        raise ValueError("only a nonzero global epoch may resume a training state")
    if args.start_epoch > 0 and args.training_state_output is None:
        raise ValueError("continued global training must save its next continuation state")
    if is_primary:
        print(
            json.dumps(
                {
                    "torch": torch.__version__,
                    "transformers": transformers.__version__,
                    "architecture": architecture,
                    "dataset": stats,
                    "training_mode": "full_parameters",
                    "decision_microbatch_size": args.decision_microbatch_size,
                    "runtime_acceleration": acceleration_identity,
                    "sft_attention_backend": attention_backend,
                    "sft_causal_conv_backend": args.causal_conv_backend,
                    "sft_memory_policy": memory_policy,
                    "world_size": world_size,
                    "expected_world_size": expected_world_size,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if args.dry_run:
        importlib.import_module("torch.distributed.fsdp")
        if not torch.cuda.is_available() or torch.cuda.device_count() != expected_world_size:
            raise RuntimeError(
                f"dry-run expected {expected_world_size} visible CUDA devices, "
                f"found {torch.cuda.device_count()}"
            )
        if sealed_runtime is not None and any(
            not torch.cuda.get_device_name(index).strip().endswith(sealed_runtime.device_model)
            or "sm{}{}".format(*torch.cuda.get_device_capability(index))
            != sealed_runtime.compute_capability
            for index in range(expected_world_size)
        ):
            raise RuntimeError("dry-run GPU devices differ from the sealed SFT runtime")
        if is_primary:
            print(
                "DRY RUN complete: tokenizer/data/config/FSDP/CUDA verified; "
                "model weights were not loaded."
            )
        return 0
    if not torch.cuda.is_available() or torch.cuda.device_count() != world_size:
        raise RuntimeError(f"probe requires exactly {world_size} visible CUDA devices")

    if is_primary:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    if distributed:
        dist.barrier()
    started = time.monotonic()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=_parameter_storage_torch_dtype(args, torch=torch),
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    configure_qwen35_causal_conv_backend(model, args.causal_conv_backend)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    qwen35_architecture = any(name.startswith("Qwen3_5") for name in architecture)
    acceleration_bindings: dict[str, Any] = {"mode": "not_applicable"}
    if qwen35_architecture:
        qwen35_config = _qwen35_text_config(config)
        layer_types = tuple(qwen35_config.layer_types)
        if len(layer_types) != qwen35_config.num_hidden_layers or set(layer_types) != {
            "linear_attention",
            "full_attention",
        }:
            raise RuntimeError("Qwen3.5 layer type layout drifted")
        expected_gated_delta_indices = tuple(
            index
            for index, layer_type in enumerate(layer_types)
            if layer_type == "linear_attention"
        )
        acceleration_bindings = _qwen35_acceleration_bindings(
            model, expected_layer_indices=expected_gated_delta_indices
        )
    active_dropout = _training_has_active_dropout(model=model, config=config, torch=torch)
    intra_step_decision_rebalance = not active_dropout
    length_order_raw = os.environ.get(_DECISION_LENGTH_ORDER_ENV, "0").strip()
    if length_order_raw not in {"0", "1"}:
        raise ValueError(f"{_DECISION_LENGTH_ORDER_ENV} must be 0 or 1")
    length_aware_decision_order = length_order_raw == "1"
    if length_aware_decision_order and not intra_step_decision_rebalance:
        raise RuntimeError(
            "length-aware decision order requires dropout-safe intra-step decision rebalance"
        )
    prefix_reuse_raw = os.environ.get(_PREFIX_REUSE_ENV, "0").strip()
    if prefix_reuse_raw not in {"0", "1"}:
        raise ValueError(f"{_PREFIX_REUSE_ENV} must be 0 or 1")
    prefix_reuse_enabled = prefix_reuse_raw == "1"
    prefix_reuse_stats: dict[str, Any] = {"enabled": prefix_reuse_enabled}
    if prefix_reuse_enabled:
        if active_dropout:
            raise RuntimeError("causal prefix reuse requires training without active dropout")
        # Dynamic RoPE changes earlier positions when the total length changes.
        # Those models retain the original per-decision execution instead.
        text_config = getattr(config, "text_config", config)
        rope = (
            getattr(text_config, "rope_parameters", None)
            or getattr(text_config, "rope_scaling", None)
            or {}
        )
        rope_type = str(rope.get("rope_type", rope.get("type", "default")))
        if "dynamic" in rope_type or rope_type == "longrope":
            prefix_reuse_enabled = False
            prefix_reuse_stats = {
                "enabled": False,
                "reason": "length_dependent_rope",
                "rope_type": rope_type,
            }
        else:
            from memdist.sft.prefix_reuse import compact_tokenized_trajectories

            max_target_tokens = int(os.environ.get(_PREFIX_REUSE_MAX_TARGET_TOKENS_ENV, "2048"))
            tokenized, prefix_reuse_stats = compact_tokenized_trajectories(
                tokenized, max_target_tokens=max_target_tokens
            )
            prefix_reuse_stats["enabled"] = True
    if is_primary:
        print(
            json.dumps(
                {"sft_execution": {
                    "length_aware_decision_order": length_aware_decision_order,
                    "prefix_reuse": prefix_reuse_stats,
                }},
                ensure_ascii=False,
            ),
            flush=True,
        )
    load_time_runtime_hash: str | None = None
    if sealed_runtime is not None:
        load_time_runtime_hash = verify_sft_runtime_binding(
            model, sealed_runtime, args.causal_conv_backend
        )
    if args.benchmark_only:
        if not qwen35_architecture:
            raise RuntimeError("Qwen3.5 speed benchmark requires a Qwen3.5 architecture")
        if qwen35_config.num_hidden_layers not in (32, 64) or tuple(
            acceleration_bindings["layer_indices"]
        ) != expected_gated_delta_indices:
            raise RuntimeError("unsupported Qwen3.5 benchmark layer layout")
        expected_mode = {
            (False, False): "fallback",
            (True, False): "fla_only",
            (False, True): "causal_only",
            (True, True): "fastpath",
        }[
            (
                bool(acceleration_identity["qwen35_fla_available"]),
                bool(acceleration_identity["qwen35_causal_conv_available"]),
            )
        ]
        if acceleration_bindings["mode"] != expected_mode:
            raise RuntimeError(
                "Qwen3.5 kernel binding differs from the benchmark runtime identity: "
                f"{acceleration_bindings['mode']} != {expected_mode}"
            )
    FullyShardedDataParallel: Any = None
    FullStateDictConfig: Any = None
    StateDictType: Any = None
    if distributed:
        fsdp = importlib.import_module("torch.distributed.fsdp")
        fsdp_wrap = importlib.import_module("torch.distributed.fsdp.wrap")
        FullStateDictConfig = fsdp.FullStateDictConfig
        FullyShardedDataParallel = fsdp.FullyShardedDataParallel
        MixedPrecision = fsdp.MixedPrecision
        ShardingStrategy = fsdp.ShardingStrategy
        StateDictType = fsdp.StateDictType
        BackwardPrefetch = fsdp.BackwardPrefetch
        ModuleWrapPolicy = fsdp_wrap.ModuleWrapPolicy

        layer_classes = {
            type(module)
            for module in model.modules()
            if type(module).__name__.endswith("DecoderLayer")
        }
        if not layer_classes:
            raise RuntimeError("could not identify a decoder layer class for FSDP wrapping")
        fsdp_memory_kwargs = _fsdp_memory_kwargs(
            memory_policy=memory_policy,
            BackwardPrefetch=BackwardPrefetch,
        )
        model = FullyShardedDataParallel(
            model,
            auto_wrap_policy=ModuleWrapPolicy(layer_classes),
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            mixed_precision=MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
                buffer_dtype=torch.bfloat16,
            ),
            device_id=torch.cuda.current_device(),
            sync_module_states=True,
            use_orig_params=True,
            limit_all_gathers=True,
            **fsdp_memory_kwargs,
        )
    else:
        model = model.cuda()
    model.train()
    parameters = list(model.parameters())
    trainable_local = sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
    total_local = sum(parameter.numel() for parameter in parameters)
    counts = torch.tensor([trainable_local, total_local], dtype=torch.int64, device="cuda")
    if distributed:
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    trainable, total = (int(value) for value in counts.tolist())
    if trainable != total:
        raise RuntimeError(f"not all parameters are trainable: {trainable}/{total}")
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, fused=True)
    adam_offloader = None
    if memory_policy.get("adam_offload_min_input_tokens") is not None:
        from memdist.sft.optimizer_offload import AdamMomentOffloadRoundTrip

        adam_offloader = AdamMomentOffloadRoundTrip(
            optimizer,
            enabled=True,
            min_input_tokens=memory_policy["adam_offload_min_input_tokens"],
            torch_module=torch,
        )
    warmup_steps = (
        args.warmup_steps
        if args.warmup_steps is not None
        else math.ceil(global_total_steps * args.warmup_ratio)
    )

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _learning_rate_multiplier(
            step=step,
            total_steps=global_total_steps,
            warmup_steps=warmup_steps,
            scheduler=args.lr_scheduler,
        ),
    )
    if args.resume_training_state is not None:
        _load_training_state(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            source=args.resume_training_state,
            torch=torch,
            distributed=distributed,
            is_primary=is_primary,
            local_rank=local_rank,
            expected_start_epoch=args.start_epoch,
            expected_start_step=global_start_step,
            global_total_epochs=global_total_epochs,
            global_total_steps=global_total_steps,
            runtime_binding_sha256=sealed_runtime_hash,
            causal_conv_backend=args.causal_conv_backend,
            cpu_offload=_parameter_storage_dtype(args) == "fp32",
        )
    if args.resume_loaded_checkpoint_output is not None:
        _save_checkpoint(
            model=model,
            tokenizer=tokenizer,
            destination=args.resume_loaded_checkpoint_output,
            distributed=distributed,
            is_primary=is_primary,
            FullyShardedDataParallel=FullyShardedDataParallel,
            FullStateDictConfig=FullStateDictConfig,
            StateDictType=StateDictType,
            torch=torch,
        )
    losses: list[float] = []
    gradient_norms: list[float] = []
    learning_rates: list[float] = []
    step_elapsed_seconds: list[float] = []
    supervised_tokens_per_step: list[int] = []
    max_input_lengths_per_step: list[int] = []
    decision_microbatches_per_step: list[int] = []
    adam_offload_per_step: list[dict[str, Any]] = []
    local_inactive_rank_microbatches = 0
    local_mixed_active_rank_microbatches = 0
    local_inactive_decision_slots = 0
    clipped_steps = 0
    torch.cuda.reset_peak_memory_stats()
    examples_seen = 0
    steps_completed = 0
    completed_epochs = 0
    validation_history: list[dict[str, Any]] = []
    best_validation: dict[str, Any] | None = None
    patience_anchor_nll: float | None = None
    stale_validations = 0
    early_stopped = False
    selected_checkpoint = args.output_dir / "checkpoint-best"
    best_checkpoint_receipt: dict[str, Any] | None = None
    for step in range(args.max_steps):
        if args.benchmark_only:
            torch.cuda.synchronize()
        step_started = time.monotonic()
        global_step = global_start_step + step
        epoch = global_step // steps_per_epoch
        step_in_epoch = global_step % steps_per_epoch
        position = step_in_epoch * world_size + local_rank
        order = _epoch_order(records=len(tokenized), epoch=epoch, seed=args.seed)
        active = position < len(order)
        decisions_by_rank = _step_decisions_by_rank(
            tokenized,
            order=order,
            step_in_epoch=step_in_epoch,
            world_size=world_size,
            rebalance=intra_step_decision_rebalance,
            length_aware=length_aware_decision_order,
        )
        local_step_decisions = decisions_by_rank[local_rank]
        local_decisions = len(local_step_decisions)
        decision_slots = torch.tensor(local_decisions, dtype=torch.int64, device="cuda")
        local_token_count = sum(
            int(decision["assistant_tokens"]) for decision in local_step_decisions
        )
        global_tokens = torch.tensor(local_token_count, dtype=torch.int64, device="cuda")
        if distributed:
            dist.all_reduce(decision_slots, op=dist.ReduceOp.MAX)
            dist.all_reduce(global_tokens, op=dist.ReduceOp.SUM)
        global_token_count = int(global_tokens.item())
        if global_token_count <= 0:
            raise RuntimeError(f"optimizer step {step + 1} has no assistant tokens")
        optimizer.zero_grad(set_to_none=True)
        offload_metrics = None
        if adam_offloader is not None:
            # Every rank constructs the complete deterministic step plan, so this
            # MAX covers all ranks without introducing another collective.
            planned_max_input_tokens = max(
                (int(decision["sequence_tokens"])
                 for rank_decisions in decisions_by_rank for decision in rank_decisions),
                default=0,
            )
            offload_metrics = adam_offloader.start(max_input_tokens=planned_max_input_tokens)
            if is_primary:
                print(json.dumps({"sft_adam_offload_start": {
                    "step": global_step + 1, **offload_metrics,
                }}), flush=True)
        local_loss_sum = torch.zeros((), dtype=torch.float64, device="cuda")
        local_max_input_length = 0
        global_decision_slots = int(decision_slots.item())
        microbatches_this_step = math.ceil(global_decision_slots / args.decision_microbatch_size)
        if is_primary:
            step_indices = order[
                step_in_epoch * world_size : (step_in_epoch + 1) * world_size
            ]
            print(
                json.dumps({"sft_step_plan": {
                    "step": global_step + 1,
                    "trajectories": len(step_indices),
                    "original_decisions": sum(stats["policy_decisions"][i] for i in step_indices),
                    "execution_sequences": sum(len(items) for items in decisions_by_rank),
                    "microbatch_waves": microbatches_this_step,
                    "input_tokens": sum(
                        item["sequence_tokens"] for items in decisions_by_rank for item in items
                    ),
                    "supervised_tokens": global_token_count,
                }}),
                flush=True,
            )
        last_progress_at = step_started
        for decision_start in range(0, global_decision_slots, args.decision_microbatch_size):
            decision_stop = min(
                decision_start + args.decision_microbatch_size,
                global_decision_slots,
            )
            decisions: list[dict[str, Any]] = []
            active_rows: list[bool] = []
            for decision_index in range(decision_start, decision_stop):
                decision_active = decision_index < local_decisions
                decisions.append(
                    local_step_decisions[decision_index] if decision_active else dummy_decision
                )
                active_rows.append(decision_active)
            active_row_count = sum(active_rows)
            local_inactive_rank_microbatches += int(active_row_count == 0)
            local_mixed_active_rank_microbatches += int(0 < active_row_count < len(active_rows))
            local_inactive_decision_slots += len(active_rows) - active_row_count
            batch = _collate_decisions(
                decisions,
                active=active_rows,
                pad_token_id=pad_token_id,
                torch=torch,
            )
            batch = {
                key: value.to(torch.cuda.current_device(), non_blocking=True)
                for key, value in batch.items()
            }
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                token_loss, decision_tokens = _selective_assistant_token_loss(
                    model=model,
                    batch=batch,
                    torch=torch,
                    active=any(active_rows),
                )
                loss = token_loss * world_size / global_token_count
            expected_decision_tokens = sum(
                int(decision["assistant_tokens"])
                for decision, decision_active in zip(decisions, active_rows, strict=True)
                if decision_active
            )
            if decision_tokens != expected_decision_tokens:
                raise RuntimeError("tokenized decision micro-batch supervision count drifted")
            if any(active_rows):
                local_loss_sum += token_loss.detach().double()
                local_max_input_length = max(
                    local_max_input_length,
                    max(
                        int(decision["sequence_tokens"])
                        for decision, decision_active in zip(decisions, active_rows, strict=True)
                        if decision_active
                    ),
                )
            if loss is None or not math.isfinite(float(loss.detach())):
                raise RuntimeError(
                    f"non-finite loss at step {step + 1}, "
                    f"decision micro-batch {decision_start + 1}:{decision_stop}: {loss}"
                )
            _backward_decision(
                loss=loss, torch=torch,
                empty_cache_before_backward=memory_policy["empty_cache_before_backward"],
                context={"rank": local_rank, "step": global_step + 1,
                         "decision_start": decision_start, "decision_stop": decision_stop},
            )
            del batch, token_loss, loss
            _empty_cache_after_decision(
                torch=torch,
                enabled=memory_policy["empty_cache_after_decision"],
            )
            now = time.monotonic()
            if is_primary and (
                now - last_progress_at >= 60 or decision_stop == global_decision_slots
            ):
                print(
                    f"[sft-progress] step={global_step + 1} "
                    f"microbatch={math.ceil(decision_stop / args.decision_microbatch_size)}"
                    f"/{microbatches_this_step} elapsed_seconds={now - step_started:.2f}",
                    flush=True,
                )
                last_progress_at = now
        global_input_length = torch.tensor(
            local_max_input_length,
            dtype=torch.int64,
            device="cuda",
        )
        if distributed:
            dist.all_reduce(global_input_length, op=dist.ReduceOp.MAX)
            dist.all_reduce(local_loss_sum, op=dist.ReduceOp.SUM)
        supervised_tokens_per_step.append(global_token_count)
        max_input_lengths_per_step.append(int(global_input_length.item()))
        decision_microbatches_per_step.append(microbatches_this_step)
        if distributed:
            grad_norm = model.clip_grad_norm_(args.max_grad_norm)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm)
        if not math.isfinite(float(grad_norm.detach())):
            raise RuntimeError(f"non-finite gradient norm at step {step + 1}")
        clipped_steps += int(float(grad_norm.detach()) > args.max_grad_norm)
        learning_rates.append(float(optimizer.param_groups[0]["lr"]))
        if adam_offloader is not None:
            # A failed backward aborts the block with valid moments on CPU.
            # Never try to restore into a still-live OOM traceback or advance
            # Adam with CPU moments; successful backward restores before step.
            offload_metrics = adam_offloader.restore()
            transfer_times = torch.tensor(
                [offload_metrics["out_wall_seconds"], offload_metrics["in_wall_seconds"]],
                dtype=torch.float64,
                device="cuda",
            )
            if distributed:
                dist.all_reduce(transfer_times, op=dist.ReduceOp.MAX)
            offload_metrics["out_wall_seconds_max"], offload_metrics["in_wall_seconds_max"] = (
                transfer_times.tolist()
            )
            adam_offload_per_step.append(dict(offload_metrics))
        optimizer.step()
        scheduler.step()
        if args.benchmark_only:
            torch.cuda.synchronize()
            elapsed = torch.tensor(
                time.monotonic() - step_started,
                dtype=torch.float64,
                device="cuda",
            )
            if distributed:
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            step_elapsed_seconds.append(float(elapsed.item()))
        else:
            step_elapsed_seconds.append(time.monotonic() - step_started)
        steps_completed = step + 1
        examples_seen += int(active)
        metrics = torch.tensor(
            [
                float((local_loss_sum / global_token_count).item()),
                float(grad_norm.detach()),
            ],
            dtype=torch.float64,
            device="cuda",
        )
        if distributed:
            # The token loss was already globally summed above.  Only the
            # rank-local FSDP norm needs averaging for the scalar log.
            metrics[1] /= world_size
            dist.all_reduce(metrics[1], op=dist.ReduceOp.SUM)
        losses.append(float(metrics[0]))
        gradient_norms.append(float(metrics[1]))
        if is_primary:
            if offload_metrics is not None:
                print(json.dumps({"sft_adam_offload_complete": {
                    "step": global_step + 1,
                    "step_wall_seconds": step_elapsed_seconds[-1],
                    **offload_metrics,
                }}), flush=True)
            print(
                f"[sft-probe] step={step + 1}/{args.max_steps} "
                f"loss={losses[-1]:.6f} grad_norm={gradient_norms[-1]:.6f} "
                f"lr={learning_rates[-1]:.3e} "
                f"rank0_allocated_gib={torch.cuda.memory_allocated() / 2**30:.2f} "
                f"rank0_peak_gib={torch.cuda.max_memory_allocated() / 2**30:.2f} "
                f"wall_seconds={step_elapsed_seconds[-1]:.2f}",
                flush=True,
            )

        epoch_complete = steps_completed % steps_per_epoch == 0
        if not epoch_complete:
            continue
        completed_epochs = steps_completed // steps_per_epoch
        global_completed_epochs = args.start_epoch + completed_epochs
        if not validation_samples or global_completed_epochs % args.validation_interval_epochs:
            continue
        metrics = _validation_metrics(
            model=model,
            samples=validation_samples,
            torch=torch,
            world_size=world_size,
            local_rank=local_rank,
            distributed=distributed,
        )
        current_validation = {
            "epoch": global_completed_epochs,
            "step": global_start_step + steps_completed,
            **metrics,
        }
        raw_best, meaningful, relative_improvement = _plateau_decision(
            raw_best_nll=(
                float(best_validation["full"]["macro_record_nll"])
                if best_validation is not None
                else None
            ),
            patience_anchor_nll=patience_anchor_nll,
            current_nll=float(current_validation["full"]["macro_record_nll"]),
            relative_min_improvement=args.early_stopping_relative_min_improvement,
        )
        current_validation["raw_best"] = raw_best
        current_validation["meaningful_improvement"] = meaningful
        current_validation["relative_improvement"] = relative_improvement
        validation_history.append(current_validation)
        if raw_best:
            best_validation = current_validation
            saved_receipt = _save_checkpoint(
                model=model,
                tokenizer=tokenizer,
                destination=selected_checkpoint,
                distributed=distributed,
                is_primary=is_primary,
                FullyShardedDataParallel=FullyShardedDataParallel,
                FullStateDictConfig=FullStateDictConfig,
                StateDictType=StateDictType,
                torch=torch,
            )
            if is_primary:
                best_checkpoint_receipt = saved_receipt
        if meaningful:
            patience_anchor_nll = float(current_validation["full"]["macro_record_nll"])
            stale_validations = 0
        else:
            stale_validations += 1
        if is_primary:
            print(
                f"[sft-validation] epoch={global_completed_epochs} "
                f"full_nll={metrics['full']['macro_record_nll']:.6f} "
                f"full_se={metrics['full']['macro_record_se']:.6f} "
                f"action_nll={metrics['action']['macro_record_nll']:.6f} "
                f"raw_best={raw_best} meaningful={meaningful} "
                f"relative_improvement={relative_improvement:.6f} "
                f"stale={stale_validations}/"
                f"{args.early_stopping_patience}",
                flush=True,
            )
        if (
            global_completed_epochs >= args.early_stopping_min_epochs
            and stale_validations >= args.early_stopping_patience
        ):
            early_stopped = True
            break

    peak_allocated = torch.tensor(
        int(torch.cuda.max_memory_allocated()), dtype=torch.int64, device="cuda"
    )
    peak_reserved = torch.tensor(
        int(torch.cuda.max_memory_reserved()), dtype=torch.int64, device="cuda"
    )
    if distributed:
        seen = torch.tensor(examples_seen, dtype=torch.int64, device="cuda")
        dist.all_reduce(seen, op=dist.ReduceOp.SUM)
        examples_seen = int(seen)
    expected_examples = len(records) * completed_epochs
    if not args.training_epochs:
        expected_examples = args.max_steps * world_size
    if examples_seen != expected_examples:
        raise RuntimeError(f"training coverage mismatch: {examples_seen} != {expected_examples}")
    if distributed:
        dist.all_reduce(peak_allocated, op=dist.ReduceOp.MAX)
        dist.all_reduce(peak_reserved, op=dist.ReduceOp.MAX)
    peak_allocated_bytes = int(peak_allocated)
    peak_reserved_bytes = int(peak_reserved)
    global_completed_epochs = args.start_epoch + completed_epochs
    global_completed_steps = global_start_step + steps_completed
    rank_microbatch_counts = torch.tensor(
        [
            local_inactive_rank_microbatches,
            local_mixed_active_rank_microbatches,
            local_inactive_decision_slots,
        ],
        dtype=torch.int64,
        device="cuda",
    )
    if distributed:
        dist.all_reduce(rank_microbatch_counts, op=dist.ReduceOp.SUM)
    inactive_rank_microbatches, mixed_active_rank_microbatches, inactive_decision_slots = (
        int(value) for value in rank_microbatch_counts.tolist()
    )
    if args.benchmark_only:
        benchmark = {
            "schema": "memdist_sft_throughput_benchmark/v1",
            "status": "passed",
            "world_size": world_size,
            "steps": steps_completed,
            "decision_microbatch_size": args.decision_microbatch_size,
            "decision_schedule": (
                "intra_step_length_descending_round_robin/v1"
                if length_aware_decision_order
                else "intra_step_global_round_robin/v1"
                if intra_step_decision_rebalance
                else "one_trajectory_per_rank/v1"
            ),
            "length_aware_decision_order": length_aware_decision_order,
            "prefix_reuse": prefix_reuse_stats,
            "active_dropout": active_dropout,
            "sft_memory_policy": memory_policy,
            "runtime_acceleration": acceleration_identity,
            "qwen35_acceleration_bindings": acceleration_bindings,
            "model_config_sha256": _sha256(args.model_path / "config.json"),
            "train_data_sha256": _sha256(args.train_data),
            "trajectory_census_sha256": (
                _sha256(args.trajectory_census) if args.trajectory_census is not None else None
            ),
            "max_length": args.max_length,
            "seed": args.seed,
            "model_checkpoint_digest": args.benchmark_model_checkpoint_digest,
            "implementation_manifest_sha256": _sha256(args.benchmark_implementation_manifest),
            "implementation_manifest": args.benchmark_implementation_manifest.read_text(
                encoding="utf-8"
            ).splitlines(),
            "source_training_certificate_sha256": _sha256(
                args.benchmark_source_training_certificate
            ),
            "step_elapsed_seconds": step_elapsed_seconds,
            "warm_step_mean_seconds": (
                sum(step_elapsed_seconds[args.benchmark_discard_steps :])
                / len(step_elapsed_seconds[args.benchmark_discard_steps :])
            ),
            "peak_cuda_bytes": peak_allocated_bytes,
            "peak_cuda_allocated_bytes": peak_allocated_bytes,
            "peak_cuda_reserved_bytes": peak_reserved_bytes,
            "losses": losses,
            "gradient_norms": gradient_norms,
            "supervised_tokens_per_step": supervised_tokens_per_step,
            "max_input_lengths_per_step": max_input_lengths_per_step,
            "decision_microbatches_per_step": decision_microbatches_per_step,
            "inactive_rank_microbatches": inactive_rank_microbatches,
            "mixed_active_rank_microbatches": mixed_active_rank_microbatches,
            "inactive_decision_slots": inactive_decision_slots,
        }
        if is_primary:
            atomic_write_json(args.output_dir / "benchmark-result.json", benchmark)
            print(json.dumps(benchmark, ensure_ascii=False), flush=True)
        if distributed:
            dist.barrier()
            dist.destroy_process_group()
        return 0
    # The final update has consumed the gradients. Free them before FSDP
    # gathers the optimizer state, which can otherwise exhaust device memory.
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    training_state_receipt: dict[str, Any] | None = None
    if args.training_state_output is not None:
        training_state_receipt = _save_training_state(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            destination=args.training_state_output,
            torch=torch,
            distributed=distributed,
            is_primary=is_primary,
            local_rank=local_rank,
            global_completed_epochs=global_completed_epochs,
            global_completed_steps=global_completed_steps,
            global_total_epochs=global_total_epochs,
            global_total_steps=global_total_steps,
            runtime_binding_sha256=sealed_runtime_hash,
            causal_conv_backend=args.causal_conv_backend,
            cpu_offload=_parameter_storage_dtype(args) == "fp32",
        )
    # The offloader owns optimizer; the explicit parameter list also owns FSDP tensors.
    # All resumable state has been saved before releasing these training-only owners.
    del scheduler, optimizer, adam_offloader, parameters
    torch.cuda.empty_cache()
    checkpoint_dir = (
        selected_checkpoint if validation_samples else args.output_dir / "checkpoint-final"
    )
    checkpoint_receipt = best_checkpoint_receipt
    if not validation_samples:
        checkpoint_receipt = _save_checkpoint(
            model=model,
            tokenizer=tokenizer,
            destination=checkpoint_dir,
            distributed=distributed,
            is_primary=is_primary,
            FullyShardedDataParallel=FullyShardedDataParallel,
            FullStateDictConfig=FullStateDictConfig,
            StateDictType=StateDictType,
            torch=torch,
        )
    del model
    from memdist.sft.checkpoint_verify import release_training_cuda_memory

    release_training_cuda_memory(torch)
    if distributed:
        dist.barrier()

    if not is_primary:
        dist.destroy_process_group()
        return 0
    saved_config = AutoConfig.from_pretrained(checkpoint_dir, trust_remote_code=True)
    index_path = checkpoint_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise RuntimeError("saved checkpoint has no safetensors index")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = sorted(set(index.get("weight_map", {}).values()))
    if not shards or any(not (checkpoint_dir / shard).is_file() for shard in shards):
        raise RuntimeError("saved checkpoint is missing one or more tensor shards")
    reload_parameters: int | None = None
    reload_forward_tokens = 0
    reload_verified = False
    reload_time_runtime_hash: str | None = None
    if not args.skip_reload_verification:
        from memdist.sft.checkpoint_verify import verify_checkpoint

        verified = verify_checkpoint(
            checkpoint_dir,
            training_parameters=total,
            input_ids=tokenized[0]["decisions"][0]["input_ids"],
            causal_conv_backend=args.causal_conv_backend,
            runtime_binding=sealed_runtime,
        )
        reload_parameters = verified["reload_parameters"]
        reload_forward_tokens = verified["reload_forward_tokens"]
        reload_time_runtime_hash = verified["reload_time_runtime_hash"]
        reload_verified = verified["reload_verified"]
    result = {
        "schema": (
            "memdist_sft_probe_result/v2"
            if sealed_runtime is not None
            else "memdist_sft_probe_result/v1"
        ),
        "status": "passed",
        "training_mode": "full_parameters",
        "parameter_storage_dtype": _parameter_storage_dtype(args),
        "distributed_strategy": "fsdp_full_shard" if distributed else "single_gpu",
        "runtime_acceleration": acceleration_identity,
        "sft_causal_conv_backend": args.causal_conv_backend,
        "sft_memory_policy": memory_policy,
        "qwen35_acceleration_bindings": acceleration_bindings,
        "sft_runtime_binding_sha256": sealed_runtime_hash,
        "sft_runtime": {
            "load_time_binding_sha256": load_time_runtime_hash,
            "resume_time_binding_sha256": (
                sealed_runtime_hash if args.resume_training_state is not None else None
            ),
            "reload_time_binding_sha256": reload_time_runtime_hash,
        }
        if sealed_runtime is not None
        else None,
        "world_size": world_size,
        "model_path": str(args.model_path),
        "model_config_sha256": _sha256(args.model_path / "config.json"),
        "train_data_sha256": _sha256(args.train_data),
        "records": len(records),
        "steps": steps_completed,
        "max_steps": args.max_steps,
        "training_epochs": completed_epochs,
        "max_training_epochs": args.training_epochs,
        "global_start_epoch": args.start_epoch,
        "global_completed_epochs": global_completed_epochs,
        "global_start_step": global_start_step,
        "global_completed_steps": global_completed_steps,
        "global_total_epochs": global_total_epochs,
        "global_total_steps": global_total_steps,
        "examples_seen": examples_seen,
        "exact_dataset_coverage": examples_seen == len(records) * completed_epochs,
        "trajectory_census": census_binding,
        "objective": {
            "name": "assistant_only_causal_cross_entropy",
            "implementation": (
                "qwen_tensor_logits_to_keep_decision_microbatch/v3"
                if sealed_runtime is not None
                else "qwen_tensor_logits_to_keep_per_online_decision/v2"
            ),
            "normalization": "global_supervised_token_mean",
            "decision_microbatch_size": args.decision_microbatch_size,
            "decision_schedule": (
                "intra_step_length_descending_round_robin/v1"
                if length_aware_decision_order
                else "intra_step_global_round_robin/v1"
                if intra_step_decision_rebalance
                else "one_trajectory_per_rank/v1"
            ),
            "length_aware_decision_order": length_aware_decision_order,
            "prefix_reuse": prefix_reuse_stats,
            "active_dropout": active_dropout,
            "forward_backward_calls": {
                "total": sum(decision_microbatches_per_step),
                "min_per_step": min(decision_microbatches_per_step),
                "max_per_step": max(decision_microbatches_per_step),
                "per_step": decision_microbatches_per_step,
            },
            "inactive_rank_microbatches": inactive_rank_microbatches,
            "mixed_active_rank_microbatches": mixed_active_rank_microbatches,
            "inactive_decision_slots": inactive_decision_slots,
            "actual_supervised_tokens": {
                "total": sum(supervised_tokens_per_step),
                "min_per_step": min(supervised_tokens_per_step),
                "max_per_step": max(supervised_tokens_per_step),
                "per_step": supervised_tokens_per_step,
            },
            "actual_max_input_length": max(max_input_lengths_per_step),
            "max_input_length_per_step": max_input_lengths_per_step,
        },
        "losses": losses,
        "gradient_norms": gradient_norms,
        "learning_rates": learning_rates,
        "step_elapsed_seconds": step_elapsed_seconds,
        "adam_state_offload_per_step": adam_offload_per_step,
        "optimizer": {
            "name": "AdamW",
            "parameter_dtype": str(_parameter_storage_torch_dtype(args, torch=torch)),
            "learning_rate": args.learning_rate,
            "lr_scheduler": args.lr_scheduler,
            "warmup_ratio": args.warmup_ratio,
            "warmup_steps": warmup_steps,
            "schedule_total_steps": global_total_steps,
            "max_grad_norm": args.max_grad_norm,
            "clipped_steps": clipped_steps,
            "clipped_step_fraction": clipped_steps / steps_completed,
        },
        "trainable_parameters": trainable,
        "total_parameters": total,
        "peak_cuda_bytes": peak_allocated_bytes,
        "peak_cuda_allocated_bytes": peak_allocated_bytes,
        "peak_cuda_reserved_bytes": peak_reserved_bytes,
        "elapsed_seconds": time.monotonic() - started,
        "checkpoint": {
            "path": str(checkpoint_dir),
            "checkpoint_saved_at": (
                checkpoint_receipt["checkpoint_saved_at"]
                if checkpoint_receipt is not None
                else None
            ),
            "save_receipt_path": str(checkpoint_dir / "checkpoint-save-receipt.json"),
            "save_receipt": checkpoint_receipt,
            "architectures": saved_config.architectures,
            "index_sha256": _sha256(index_path),
            "shards": shards,
            "reload_parameters": reload_parameters,
            "reload_forward_tokens": reload_forward_tokens,
            "reload_verified": reload_verified,
        },
        "resume_training_state": {
            "path": str(args.resume_training_state),
            "receipt_sha256": _sha256(args.resume_training_state / "training-state-receipt.json"),
        }
        if args.resume_training_state is not None
        else None,
        "training_state": {
            "path": str(args.training_state_output),
            "receipt_sha256": _sha256(args.training_state_output / "training-state-receipt.json"),
            "receipt": training_state_receipt,
        }
        if args.training_state_output is not None
        else None,
        "validation": {
            "enabled": bool(validation_samples),
            "data_sha256": _sha256(args.validation_data)
            if args.validation_data is not None
            else None,
            "records": len(validation_records),
            "interval_epochs": args.validation_interval_epochs,
            "patience": args.early_stopping_patience,
            "min_epochs": args.early_stopping_min_epochs,
            "relative_min_improvement": args.early_stopping_relative_min_improvement,
            "early_stopped": early_stopped,
            "history": validation_history,
            "selected_epoch": best_validation["epoch"] if best_validation else None,
        },
    }
    if args.resume_loaded_checkpoint_output is not None:
        result["resume_loaded_checkpoint"] = str(args.resume_loaded_checkpoint_output)
    atomic_write_json(args.output_dir / "probe-result.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if distributed:
        dist.destroy_process_group()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--trajectory-census", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--decision-microbatch-size", type=int, default=1)
    parser.add_argument("--parameter-storage-dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--causal-conv-backend", choices=("auto", "torch"), default="auto")
    parser.add_argument("--sft-runtime-binding", type=Path)
    parser.add_argument("--expected-sft-runtime-binding-sha256")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--benchmark-discard-steps", type=int, default=2)
    parser.add_argument("--benchmark-implementation-manifest", type=Path)
    parser.add_argument("--benchmark-model-checkpoint-digest")
    parser.add_argument("--benchmark-source-training-certificate", type=Path)
    parser.add_argument("--training-epochs", type=int)
    parser.add_argument("--global-total-epochs", type=int)
    parser.add_argument("--start-epoch", type=int, default=0)
    parser.add_argument("--resume-training-state", type=Path)
    parser.add_argument("--resume-loaded-checkpoint-output", type=Path)
    parser.add_argument("--training-state-output", type=Path)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--lr-scheduler", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--validation-data", type=Path)
    parser.add_argument("--validation-interval-epochs", type=int, default=2)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--early-stopping-min-epochs", type=int, default=8)
    parser.add_argument("--early-stopping-relative-min-improvement", type=float, default=0.0025)
    parser.add_argument("--skip-reload-verification", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (
        not args.model_path.is_dir()
        or not args.train_data.is_file()
        or (args.trajectory_census is not None and not args.trajectory_census.is_file())
        or (args.sft_runtime_binding is not None and not args.sft_runtime_binding.is_file())
        or (args.validation_data is not None and not args.validation_data.is_file())
    ):
        parser.error("model, train data, and optional validation data must exist")
    if (
        args.max_length <= 0
        or args.max_steps <= 0
        or args.decision_microbatch_size <= 0
        or args.benchmark_discard_steps < 0
        or (args.benchmark_only and args.benchmark_discard_steps >= args.max_steps)
        or args.learning_rate <= 0
        or args.max_grad_norm <= 0
        or not 0.0 <= args.warmup_ratio < 1.0
        or (args.warmup_steps is not None and args.warmup_steps < 0)
        or (args.training_epochs is not None and args.training_epochs <= 0)
        or (args.global_total_epochs is not None and args.global_total_epochs <= 0)
        or args.start_epoch < 0
        or args.validation_interval_epochs <= 0
        or args.early_stopping_patience <= 0
        or args.early_stopping_min_epochs <= 0
        or not 0.0 <= args.early_stopping_relative_min_improvement < 1.0
    ):
        parser.error("length, steps, and learning rate must be positive")
    if args.resume_training_state is not None and not args.resume_training_state.is_dir():
        parser.error("resume training state directory does not exist")
    if args.resume_loaded_checkpoint_output is not None and args.resume_training_state is None:
        parser.error("resume-loaded checkpoint output requires a resumed training state")
    if args.benchmark_only and (
        args.resume_training_state is not None
        or args.training_state_output is not None
        or args.validation_data is not None
        or args.training_epochs is not None
        or args.benchmark_implementation_manifest is None
        or not args.benchmark_implementation_manifest.is_file()
        or args.benchmark_source_training_certificate is None
        or not args.benchmark_source_training_certificate.is_file()
        or not isinstance(args.benchmark_model_checkpoint_digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", args.benchmark_model_checkpoint_digest) is None
    ):
        parser.error(
            "benchmark-only mode requires sealed implementation/model identities and "
            "cannot resume, save continuation state, or validate"
        )
    if args.warmup_steps is not None and args.warmup_ratio:
        parser.error("warmup steps and warmup ratio are mutually exclusive")
    if (
        not args.benchmark_only
        and args.decision_microbatch_size != 1
        and args.sft_runtime_binding is None
    ):
        parser.error("formal decision microbatching requires a sealed SFT runtime binding")
    if (args.sft_runtime_binding is None) != (args.expected_sft_runtime_binding_sha256 is None):
        parser.error("SFT runtime binding and expected hash must be provided together")
    if args.expected_sft_runtime_binding_sha256 is not None and (
        len(args.expected_sft_runtime_binding_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in args.expected_sft_runtime_binding_sha256
        )
    ):
        parser.error("expected SFT runtime binding hash must be lowercase SHA256")
    if args.validation_data is not None:
        if args.training_epochs is None:
            parser.error("adaptive SFT requires an explicit maximum training epoch count")
        if args.training_epochs < args.validation_interval_epochs:
            parser.error("adaptive SFT must reach at least one validation boundary")
        if args.lr_scheduler != "constant" or args.warmup_steps is None:
            parser.error(
                "adaptive SFT requires horizon-independent constant LR and fixed warmup steps"
            )
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
