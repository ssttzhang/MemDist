"""Exact, immutable token census for one outer's sealed SFT trajectories."""

from __future__ import annotations

import hashlib
import json
import math
import numbers
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from memdist.contracts.base import StrictModel, canonical_json, sha256_json
from memdist.sft.checkpoint_manifest import ModelCheckpointManifest
from memdist.sft.records import (
    FullTrajectorySFTRecord,
    chat_template_kwargs,
    chat_template_messages,
    policy_decision_messages,
    policy_decision_tools,
)


class TrajectoryTokenCount(StrictModel):
    record_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    decisions: int = Field(gt=0)
    decision_tokens: tuple[int, ...] = Field(min_length=1)
    assistant_tokens: tuple[int, ...] = Field(min_length=1)
    total_assistant_tokens: int = Field(gt=0)
    tokens: int = Field(gt=0)

    @model_validator(mode="after")
    def _decision_coverage_is_exact(self) -> TrajectoryTokenCount:
        if self.decisions != len(self.decision_tokens) or self.decisions != len(
            self.assistant_tokens
        ):
            raise ValueError("trajectory decision count differs from its token counts")
        if any(tokens <= 0 for tokens in self.decision_tokens):
            raise ValueError("trajectory contains a non-positive decision token count")
        if any(tokens <= 0 for tokens in self.assistant_tokens):
            raise ValueError("trajectory contains a non-positive assistant token count")
        if self.total_assistant_tokens != sum(self.assistant_tokens):
            raise ValueError("trajectory assistant-token total is inconsistent")
        if self.tokens != max(self.decision_tokens):
            raise ValueError("trajectory maximum differs from its decision token counts")
        return self


class SFTTrajectoryCensus(StrictModel):
    census_schema: Literal["memdist_sft_trajectory_census/v2"] = (
        "memdist_sft_trajectory_census/v2"
    )
    run_plan_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    records: int = Field(gt=0)
    base_model_id: Literal["Qwen3.5-9B", "Qwen3.5-35B-A3B"] = "Qwen3.5-9B"
    base_model_checkpoint_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    base_model_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tokenizer_class: str = Field(min_length=1)
    tokenizer_identity_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    chat_template_contract: Literal["hf_apply_chat_template_thinking_false/v1"] = (
        "hf_apply_chat_template_thinking_false/v1"
    )
    token_count_contract: Literal["max_online_policy_decision_context/v1"] = (
        "max_online_policy_decision_context/v1"
    )
    model_max_context: int = Field(gt=0)
    token_counts: tuple[TrajectoryTokenCount, ...] = Field(min_length=1)
    max_trajectory_tokens: int = Field(gt=0)
    max_length: int = Field(gt=0, multiple_of=1024)

    @model_validator(mode="after")
    def _coverage_and_limit_are_exact(self) -> SFTTrajectoryCensus:
        if self.records != len(self.token_counts):
            raise ValueError("trajectory census does not cover every SFT record")
        ids = tuple(item.record_id for item in self.token_counts)
        if len(ids) != len(set(ids)):
            raise ValueError("trajectory census contains duplicate record IDs")
        observed_max = max(item.tokens for item in self.token_counts)
        if self.max_trajectory_tokens != observed_max:
            raise ValueError("trajectory census maximum differs from its record counts")
        if self.max_length != math.ceil(observed_max / 1024) * 1024:
            raise ValueError("trajectory max_length is not the exact 1024-token ceiling")
        if self.max_length > self.model_max_context:
            raise ValueError("full SFT trajectory exceeds the model context window")
        return self


def census_path(protocol: Path) -> Path:
    return protocol / "sft-trajectory-census.json"


def census_sha256(census: SFTTrajectoryCensus) -> str:
    return hashlib.sha256((canonical_json(census) + "\n").encode("utf-8")).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _flat_token_ids(value: Any) -> list[int]:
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
        raise ValueError("tokenizer did not return a flat token sequence")
    if not all(isinstance(token, numbers.Integral) for token in value):
        raise ValueError("tokenizer returned a non-integer token ID")
    return [int(token) for token in value]


def render_policy_decision_token_ids(
    tokenizer: Any, record: FullTrajectorySFTRecord
) -> tuple[list[int], ...]:
    """Render each context exactly as one online policy decision.

    In particular, SEED prompts are independent single-user calls whose text
    already includes rolling history; they must never be concatenated into a
    synthetic multi-turn conversation.
    """

    return tuple(
        _flat_token_ids(
            tokenizer.apply_chat_template(
                chat_template_messages(decision),
                tokenize=True,
                add_generation_prompt=False,
                enable_thinking=False,
                **chat_template_kwargs(tools),
            )
        )
        for decision, tools in zip(
            policy_decision_messages(record), policy_decision_tools(record), strict=True
        )
    )


def _find_subsequence(sequence: Sequence[int], needle: Sequence[int], start: int) -> int:
    if not needle:
        raise ValueError("token boundary marker is empty")
    stop = len(sequence) - len(needle) + 1
    for position in range(start, max(start, stop)):
        if list(sequence[position : position + len(needle)]) == list(needle):
            return position
    return -1


def assistant_target_tokens(
    tokenizer: Any, messages: Sequence[Any], full_ids: list[int]
) -> int:
    """Count the final assistant target independently for the sealed census."""

    reserved_markers = ("<|im_start|>", "<|im_end|>")
    if any(
        any(marker in (message.content or "") for marker in reserved_markers)
        for message in messages
    ):
        raise ValueError("message content contains a reserved Qwen chat boundary marker")
    header_ids = _flat_token_ids(
        tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    )
    end_ids = _flat_token_ids(tokenizer.encode("<|im_end|>\n", add_special_tokens=False))
    thinking_off_ids = _flat_token_ids(
        tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    )
    cursor = 0
    ranges: list[tuple[int, int]] = []
    while True:
        header = _find_subsequence(full_ids, header_ids, cursor)
        if header < 0:
            break
        content_start = header + len(header_ids)
        end = _find_subsequence(full_ids, end_ids, content_start)
        if end < 0:
            raise ValueError("assistant segment has no closing Qwen chat boundary")
        if full_ids[content_start : content_start + len(thinking_off_ids)] == thinking_off_ids:
            content_start += len(thinking_off_ids)
        stop = end + len(end_ids)
        ranges.append((content_start, stop))
        cursor = stop
    expected = sum(message.role == "assistant" for message in messages)
    if len(ranges) != expected or not ranges:
        raise ValueError("rendered assistant segment count mismatch")
    start, stop = ranges[-1]
    return stop - start


def _jsonable_tokenizer_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable_tokenizer_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_jsonable_tokenizer_value(item) for item in value]
    return str(value)


def tokenizer_identity(tokenizer: Any) -> tuple[str, str]:
    tokenizer_class = type(tokenizer).__name__
    vocabulary = tokenizer.get_vocab()
    if not isinstance(vocabulary, Mapping) or not vocabulary:
        raise ValueError("tokenizer vocabulary is empty or malformed")
    payload = {
        "tokenizer_class": tokenizer_class,
        "vocabulary": sorted((str(token), int(index)) for token, index in vocabulary.items()),
        "special_tokens_map": _jsonable_tokenizer_value(tokenizer.special_tokens_map),
        "chat_template": _jsonable_tokenizer_value(tokenizer.chat_template),
    }
    return tokenizer_class, sha256_json(payload)


def model_max_context(config: Mapping[str, Any]) -> int:
    text_config = config.get("text_config")
    candidates = []
    if isinstance(text_config, Mapping):
        candidates.append(text_config.get("max_position_embeddings"))
    candidates.append(config.get("max_position_embeddings"))
    for value in candidates:
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    raise ValueError("Qwen3.5 config does not declare max_position_embeddings")


def build_census(
    *,
    run_plan_hash: str,
    dataset: Path,
    records: Sequence[FullTrajectorySFTRecord],
    base_manifest: ModelCheckpointManifest,
    tokenizer: Any,
    model_config: Mapping[str, Any],
) -> SFTTrajectoryCensus:
    if base_manifest.model_id not in {"Qwen3.5-9B", "Qwen3.5-35B-A3B"}:
        raise ValueError("trajectory census requires the frozen Qwen3.5 base model")
    contexts = tuple(policy_decision_messages(record) for record in records)
    rendered = tuple(render_policy_decision_token_ids(tokenizer, record) for record in records)
    counts = tuple(
        TrajectoryTokenCount(
            record_id=record.record_id,
            decisions=len(decisions),
            decision_tokens=tuple(len(token_ids) for token_ids in decisions),
            assistant_tokens=tuple(
                assistant_target_tokens(tokenizer, messages, token_ids)
                for messages, token_ids in zip(record_contexts, decisions, strict=True)
            ),
            total_assistant_tokens=sum(
                assistant_target_tokens(tokenizer, messages, token_ids)
                for messages, token_ids in zip(record_contexts, decisions, strict=True)
            ),
            tokens=max(len(token_ids) for token_ids in decisions),
        )
        for record, record_contexts, decisions in zip(
            records, contexts, rendered, strict=True
        )
    )
    tokenizer_class, tokenizer_digest = tokenizer_identity(tokenizer)
    return SFTTrajectoryCensus(
        run_plan_hash=run_plan_hash,
        dataset_sha256=_sha256(dataset),
        records=len(records),
        base_model_id=base_manifest.model_id,
        base_model_checkpoint_digest=base_manifest.checkpoint_digest,
        base_model_config_sha256=base_manifest.config_sha256,
        tokenizer_class=tokenizer_class,
        tokenizer_identity_sha256=tokenizer_digest,
        model_max_context=model_max_context(model_config),
        token_counts=counts,
        max_trajectory_tokens=max(item.tokens for item in counts),
        max_length=math.ceil(max(item.tokens for item in counts) / 1024) * 1024,
    )


def create_census(
    *,
    run_plan_hash: str,
    dataset: Path,
    records: Sequence[FullTrajectorySFTRecord],
    base_checkpoint: Path,
    base_manifest: ModelCheckpointManifest,
) -> SFTTrajectoryCensus:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_checkpoint, trust_remote_code=True)
    config = json.loads((base_checkpoint / "config.json").read_text(encoding="utf-8"))
    return build_census(
        run_plan_hash=run_plan_hash,
        dataset=dataset,
        records=records,
        base_manifest=base_manifest,
        tokenizer=tokenizer,
        model_config=config,
    )


def verify_runtime_census(
    *,
    census: SFTTrajectoryCensus,
    census_file: Path,
    dataset: Path,
    records: Sequence[FullTrajectorySFTRecord],
    tokenizer: Any,
    model_config: Mapping[str, Any],
) -> dict[str, Any]:
    tokenizer_class, tokenizer_digest = tokenizer_identity(tokenizer)
    contexts = tuple(policy_decision_messages(record) for record in records)
    rendered = tuple(render_policy_decision_token_ids(tokenizer, record) for record in records)
    counts = tuple(
        TrajectoryTokenCount(
            record_id=record.record_id,
            decisions=len(decisions),
            decision_tokens=tuple(len(token_ids) for token_ids in decisions),
            assistant_tokens=tuple(
                assistant_target_tokens(tokenizer, messages, token_ids)
                for messages, token_ids in zip(record_contexts, decisions, strict=True)
            ),
            total_assistant_tokens=sum(
                assistant_target_tokens(tokenizer, messages, token_ids)
                for messages, token_ids in zip(record_contexts, decisions, strict=True)
            ),
            tokens=max(len(token_ids) for token_ids in decisions),
        )
        for record, record_contexts, decisions in zip(
            records, contexts, rendered, strict=True
        )
    )
    if (
        census.dataset_sha256 != _sha256(dataset)
        or census.records != len(records)
        or census.tokenizer_class != tokenizer_class
        or census.tokenizer_identity_sha256 != tokenizer_digest
        or census.token_counts != counts
        or census.model_max_context != model_max_context(model_config)
    ):
        raise ValueError("runtime tokenizer/dataset differs from the sealed trajectory census")
    return {
        "census_sha256": _sha256(census_file),
        "base_model_checkpoint_digest": census.base_model_checkpoint_digest,
        "base_model_config_sha256": census.base_model_config_sha256,
        "tokenizer_class": census.tokenizer_class,
        "tokenizer_identity_sha256": census.tokenizer_identity_sha256,
        "token_count_contract": census.token_count_contract,
        "model_max_context": census.model_max_context,
        "max_trajectory_tokens": census.max_trajectory_tokens,
        "max_length": census.max_length,
        "token_counts_sha256": sha256_json(
            [item.model_dump(mode="json") for item in census.token_counts]
        ),
    }
