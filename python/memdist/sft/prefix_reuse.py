"""Share exact causal prefixes inside one trajectory, retaining every target.

This changes execution sequences only. Callers retain trajectory sampling,
optimizer boundaries and the original global supervised-token denominator.
Training must be deterministic (in particular, no active dropout); callers must
verify model-specific length-dependent behavior before enabling this path.
No KV cache is detached: one ordinary causal forward/backward supervises all
original target spans in each compatible chain.
"""

from __future__ import annotations

from typing import Any


def compact_trajectory_prefixes(
    sample: dict[str, Any], *, max_target_tokens: int = 2048
) -> dict[str, Any]:
    """Return a copy with disjoint targets on token-prefix chains combined.

    Prefix comparisons use already rendered input IDs, never message text or a
    reconstructed conversation. A template rewrite or context compaction thus
    starts a separate sequence. Overlapping supervision also stays separate,
    even when both labels have the same value: it represents two loss terms.
    ``max_target_tokens`` limits the union's LM-head projection size. A single
    original decision above that capacity remains intact in its own chain.
    """
    if max_target_tokens <= 0:
        raise ValueError("max_target_tokens must be positive")
    original = sample["decisions"]
    chains: list[dict[str, Any]] = []
    input_tokens = 0
    supervised_tokens = 0
    overlap_fallbacks = 0
    nonprefix_fallbacks = 0
    capacity_fallbacks = 0
    for source_index, decision in enumerate(original):
        ids = list(decision["input_ids"])
        labels = list(decision["labels"])
        if not ids or len(ids) != len(labels) or labels[0] != -100:
            raise ValueError(
                "prefix reuse requires aligned causal IDs/labels and masked position zero"
            )
        if any(label != -100 and label != token for token, label in zip(ids, labels, strict=True)):
            raise ValueError("supervised labels must match their original input tokens")
        count = sum(label != -100 for label in labels)
        if count != decision["assistant_tokens"] or len(ids) != decision["sequence_tokens"]:
            raise ValueError("decision token counts disagree with its original IDs/labels")
        input_tokens += len(ids)
        supervised_tokens += count
        has_prefix = False
        capacity_limited = False
        for chain in chains:
            chain_ids = chain["input_ids"]
            common_length = min(len(ids), len(chain_ids))
            if ids[:common_length] != chain_ids[:common_length]:
                continue
            has_prefix = True
            if any(
                labels[position] != -100 and chain["labels"][position] != -100
                for position in range(common_length)
            ):
                continue
            if count + chain["assistant_tokens"] > max_target_tokens:
                capacity_limited = True
                continue
            # Keep the longest exact sequence and take the disjoint label union.
            if len(ids) > len(chain_ids):
                combined = dict(decision)
                combined["input_ids"] = ids
                combined["labels"] = labels
                for position, label in enumerate(chain["labels"]):
                    if label != -100:
                        labels[position] = label
                combined["prefix_source_indices"] = [*chain["prefix_source_indices"], source_index]
                combined["assistant_tokens"] = chain["assistant_tokens"] + count
                chain.clear()
                chain.update(combined)
            else:
                for position, label in enumerate(labels):
                    if label != -100:
                        chain["labels"][position] = label
                chain["assistant_tokens"] += count
                chain["prefix_source_indices"].append(source_index)
            break
        else:
            if chains:
                capacity_fallbacks += int(capacity_limited)
                overlap_fallbacks += int(has_prefix and not capacity_limited)
                nonprefix_fallbacks += int(not has_prefix)
            chain = dict(decision)
            chain.update(input_ids=ids, labels=labels, prefix_source_indices=[source_index])
            chains.append(chain)
    execution_tokens = sum(len(chain["input_ids"]) for chain in chains)
    result = dict(sample)
    result["decisions"] = chains
    result["prefix_reuse"] = {
        "original_decisions": len(original),
        "execution_sequences": len(chains),
        "executed_decisions": len(chains),
        "merged_decisions": len(original) - len(chains),
        "original_input_tokens": input_tokens,
        "execution_input_tokens": execution_tokens,
        "executed_input_tokens": execution_tokens,
        "supervised_tokens": supervised_tokens,
        "original_assistant_tokens": supervised_tokens,
        "executed_assistant_tokens": sum(chain["assistant_tokens"] for chain in chains),
        "max_target_tokens": max_target_tokens,
        "input_token_reduction_fraction": 1.0 - execution_tokens / input_tokens
        if input_tokens
        else 0.0,
        "overlap_fallback_decisions": overlap_fallbacks,
        "nonprefix_fallback_decisions": nonprefix_fallbacks,
        "capacity_fallback_decisions": capacity_fallbacks,
    }
    return result


def compact_tokenized_trajectories(
    samples: list[dict[str, Any]], *, max_target_tokens: int = 2048
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compact each trajectory independently; never combine optimizer steps."""
    if max_target_tokens <= 0:
        raise ValueError("max_target_tokens must be positive")
    compacted = [
        compact_trajectory_prefixes(sample, max_target_tokens=max_target_tokens)
        for sample in samples
    ]
    totals = {
        key: sum(sample["prefix_reuse"][key] for sample in compacted)
        for key in (
            "original_decisions",
            "execution_sequences",
            "merged_decisions",
            "original_input_tokens",
            "execution_input_tokens",
            "supervised_tokens",
            "overlap_fallback_decisions",
            "nonprefix_fallback_decisions",
            "capacity_fallback_decisions",
            "executed_decisions",
            "executed_input_tokens",
            "original_assistant_tokens",
            "executed_assistant_tokens",
        )
    }
    total_input = totals["original_input_tokens"]
    totals["trajectories"] = len(samples)
    totals["max_target_tokens"] = max_target_tokens
    totals["input_token_reduction_fraction"] = (
        1.0 - totals["execution_input_tokens"] / total_input if total_input else 0.0
    )
    return compacted, totals
