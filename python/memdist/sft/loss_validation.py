"""Measure full-assistant and Action-only NLL on disjoint SFT trajectories."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

from memdist.contracts.base import atomic_write_json
from memdist.sft.probe import _assistant_only_labels, _flat_token_ids, _read_records
from memdist.sft.records import (
    FullTrajectorySFTRecord,
    chat_template_kwargs,
    chat_template_messages,
    policy_decision_messages,
    policy_decision_tools,
)

_ACTION_LINE = re.compile(r"(?im)^Action:[^\r\n]*")
_ACTION_TAG = re.compile(r"(?is)<action>.*?</action>")
_TOOL_CALL_TAG = re.compile(r"(?s)<tool_call>.*?</tool_call>")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _action_only_labels(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    rendered: str,
    full_ids: list[int],
    *,
    target_last_assistant_only: bool = False,
    native_tool_calls: bool = False,
) -> tuple[list[int], int, int, int]:
    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    encoded_ids = _flat_token_ids(encoded)
    if encoded_ids != full_ids:
        raise ValueError("chat-template text and tokenized forms differ")
    offsets = encoded.get("offset_mapping")
    if hasattr(offsets, "tolist"):
        offsets = offsets.tolist()
    if (
        isinstance(offsets, list)
        and len(offsets) == 1
        and isinstance(offsets[0], list)
        and offsets[0]
        and isinstance(offsets[0][0], (list, tuple))
    ):
        offsets = offsets[0]
    if not isinstance(offsets, list) or len(offsets) != len(full_ids):
        raise ValueError("fast tokenizer did not return one offset per token")

    labels = [-100] * len(full_ids)
    cursor = 0
    expected_assistant_turns = sum(message.get("role") == "assistant" for message in messages)
    assistant_turns = 0
    action_turns = 0
    action_ranges_by_turn: list[list[tuple[int, int]]] = []
    header = "<|im_start|>assistant\n"
    end_marker = "<|im_end|>"
    while True:
        header_at = rendered.find(header, cursor)
        if header_at < 0:
            break
        assistant_turns += 1
        content_at = header_at + len(header)
        end_at = rendered.find(end_marker, content_at)
        if end_at < 0:
            raise ValueError("rendered assistant segment has no closing chat marker")
        rendered_content = rendered[content_at:end_at]
        matches = (
            list(_TOOL_CALL_TAG.finditer(rendered_content))
            if native_tool_calls
            else [
                *list(_ACTION_LINE.finditer(rendered_content)),
                *list(_ACTION_TAG.finditer(rendered_content)),
            ]
        )
        matches.sort(key=lambda match: match.start())
        if len(matches) > 1 and not native_tool_calls:
            raise ValueError("rendered assistant response contains multiple Action lines")
        turn_ranges: list[tuple[int, int]] = []
        if matches:
            action_turns += 1
            turn_ranges.extend(
                (content_at + match.start(), content_at + match.end()) for match in matches
            )
        action_ranges_by_turn.append(turn_ranges)
        cursor = end_at + len(end_marker)
    if assistant_turns != expected_assistant_turns:
        raise ValueError(
            "rendered assistant segment count mismatch: "
            f"expected {expected_assistant_turns}, got {assistant_turns}"
        )

    selected_ranges = (
        action_ranges_by_turn[-1]
        if target_last_assistant_only and action_ranges_by_turn
        else [item for turn in action_ranges_by_turn for item in turn]
    )
    if target_last_assistant_only:
        action_turns = int(bool(selected_ranges))
    for position, offset in enumerate(offsets):
        if not isinstance(offset, (list, tuple)) or len(offset) != 2:
            raise ValueError("malformed tokenizer offset")
        start, stop = int(offset[0]), int(offset[1])
        if stop <= start:
            continue
        if any(
            start < action_stop and stop > action_start
            for action_start, action_stop in selected_ranges
        ):
            labels[position] = full_ids[position]
    action_tokens = sum(label != -100 for label in labels)
    if action_turns and not action_tokens:
        raise ValueError("Action lines produced no loss tokens")
    return labels, action_tokens, assistant_turns, action_turns


def _tokenize(tokenizer: Any, record: Any, max_length: int) -> dict[str, Any]:
    decisions: list[dict[str, Any]] = []
    contexts = zip(policy_decision_messages(record), policy_decision_tools(record), strict=True)
    for decision_index, (context, tools) in enumerate(contexts, start=1):
        messages = chat_template_messages(context)
        template_kwargs = chat_template_kwargs(tools)
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
            **template_kwargs,
        )
        if not isinstance(rendered, str):
            raise ValueError("chat template did not render text")
        full_ids = _flat_token_ids(
            tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                enable_thinking=False,
                **template_kwargs,
            )
        )
        if len(full_ids) > max_length:
            raise ValueError(
                f"record {record.record_id} decision {decision_index} has {len(full_ids)} "
                f"tokens above max_length={max_length}"
            )
        full_labels, full_tokens = _assistant_only_labels(
            tokenizer,
            messages,
            full_ids,
            target_last_assistant_only=True,
        )
        action_labels, action_tokens, assistant_turns, action_turns = _action_only_labels(
            tokenizer,
            messages,
            rendered,
            full_ids,
            target_last_assistant_only=True,
            native_tool_calls=record.native_messages,
        )
        decisions.append(
            {
                "input_ids": full_ids,
                "full_labels": full_labels,
                "action_labels": action_labels,
                "full_tokens": full_tokens,
                "action_tokens": action_tokens,
                "assistant_turns": assistant_turns,
                "action_turns": action_turns,
            }
        )
    return {
        "decisions": decisions,
        "sequence_tokens": max(len(item["input_ids"]) for item in decisions),
        "full_tokens": sum(item["full_tokens"] for item in decisions),
        "action_tokens": sum(item["action_tokens"] for item in decisions),
        "assistant_turns": len(decisions),
        "action_turns": sum(item["action_turns"] for item in decisions),
    }


def _aggregate(rows: list[dict[str, Any]], prefix: str) -> dict[str, float | int]:
    token_count = sum(int(row[f"{prefix}_tokens"]) for row in rows)
    loss_sum = sum(float(row[f"{prefix}_loss_sum"]) for row in rows)
    means = [
        float(row[f"{prefix}_loss_sum"]) / int(row[f"{prefix}_tokens"])
        for row in rows
        if int(row[f"{prefix}_tokens"]) > 0
    ]
    return {
        "records": len(means),
        "tokens": token_count,
        "token_weighted_nll": loss_sum / token_count,
        "macro_record_nll": statistics.fmean(means),
        "macro_record_se": statistics.stdev(means) / math.sqrt(len(means))
        if len(means) > 1
        else 0.0,
    }


def run(args: argparse.Namespace) -> int:
    records: list[FullTrajectorySFTRecord] = []
    for record in _read_records(args.validation_data):
        if not isinstance(record, FullTrajectorySFTRecord):
            raise ValueError("the legacy token-loss validator does not accept native tool records")
        records.append(record)

    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    AutoModelForCausalLM = transformers.AutoModelForCausalLM
    AutoTokenizer = transformers.AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    tokenized = [_tokenize(tokenizer, record, args.max_length) for record in records]
    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation=args.attn_implementation,
    )
    model.to(args.device)
    model.eval()
    rows: list[dict[str, Any]] = []
    for position, (record, sample) in enumerate(zip(records, tokenized, strict=True), start=1):
        full_tokens = 0
        full_loss_sum = 0.0
        action_tokens = 0
        action_loss_sum = 0.0
        for decision in sample["decisions"]:
            input_ids = torch.tensor([decision["input_ids"]], dtype=torch.long, device=args.device)
            with torch.inference_mode():
                logits = model(input_ids=input_ids, use_cache=False).logits[0, :-1, :]
            full_labels = torch.tensor(
                decision["full_labels"][1:], dtype=torch.long, device=args.device
            )
            full_mask = full_labels.ne(-100)
            full_losses = torch.nn.functional.cross_entropy(
                logits[full_mask], full_labels[full_mask], reduction="none"
            )
            action_labels = torch.tensor(
                decision["action_labels"][1:], dtype=torch.long, device=args.device
            )
            action_mask = action_labels.ne(-100)
            action_losses = torch.nn.functional.cross_entropy(
                logits[action_mask], action_labels[action_mask], reduction="none"
            )
            full_tokens += int(full_mask.sum().item())
            full_loss_sum += float(full_losses.float().sum().item())
            action_tokens += int(action_mask.sum().item())
            action_loss_sum += float(action_losses.float().sum().item())
            del input_ids, logits, full_labels, full_losses, action_labels, action_losses
        row = {
            "record_id": record.record_id,
            "case_id": record.case_id,
            "outcome": record.outcome,
            "sequence_tokens": sample["sequence_tokens"],
            "full_tokens": full_tokens,
            "full_loss_sum": full_loss_sum,
            "action_tokens": action_tokens,
            "action_loss_sum": action_loss_sum,
            "assistant_turns": sample["assistant_turns"],
            "action_turns": sample["action_turns"],
        }
        rows.append(row)
        print(f"[{args.label}] {position}/{len(records)}", flush=True)

    result = {
        "schema": "memdist_sft_loss_validation/v1",
        "label": args.label,
        "model_path": str(args.model_path),
        "model_config_sha256": _sha256(args.model_path / "config.json"),
        "validation_data": str(args.validation_data),
        "validation_data_sha256": _sha256(args.validation_data),
        "records": len(rows),
        "passes": sum(row["outcome"] == "pass" for row in rows),
        "full": _aggregate(rows, "full"),
        "action": _aggregate(rows, "action"),
        "by_outcome": {
            outcome: {
                "full": _aggregate([row for row in rows if row["outcome"] == outcome], "full"),
                "action": _aggregate([row for row in rows if row["outcome"] == outcome], "action"),
            }
            for outcome in ("pass", "fail")
        },
        "rows": rows,
    }
    atomic_write_json(args.output, result)
    print(
        json.dumps(
            {key: result[key] for key in ("label", "records", "full", "action")},
            sort_keys=True,
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--validation-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--attn-implementation", default="sdpa")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
