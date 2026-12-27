"""Assemble the WebShop adapter around the official MemRL backend."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Any

from memdist.benchmarks.evaluation import aggregate_evaluation_batches
from memdist.benchmarks.memrl import MemRLBatchResult
from memdist.benchmarks.seed_event_store import to_sft_examples
from memdist.benchmarks.webshop.adapter import WebshopAdapter
from memdist.benchmarks.webshop.report import rollout_batch
from memdist.benchmarks.webshop.splits import DevelopmentSource, load_case_selection
from memdist.contracts import MemoryAccess, MemoryCarry, RolloutBatch, RolloutPurpose

OfficialExecutor = Callable[
    [object, str, tuple[str, ...], MemoryAccess, RolloutPurpose], MemRLBatchResult
]
OfficialAttemptExecutor = Callable[..., MemRLBatchResult]


def _case(case_id: str) -> tuple[str, int]:
    suite, split, index = case_id.split(":")
    if suite != "webshop":
        raise ValueError(f"not a WebShop case: {case_id}")
    return split, int(index)


def build_official_adapter(
    *,
    data_root: Path,
    split_manifest: Path,
    execute: OfficialExecutor,
    execute_attempts: OfficialAttemptExecutor | None = None,
    apply_memory_carry: Callable[[MemoryCarry], None],
    development_source: DevelopmentSource = "valid",
) -> WebshopAdapter:
    """Bind fixed cases, official sessions and MemRL execution in one wrapper."""

    webshop = import_module("memrl.tasks.webshop")
    backend_type: Any = webshop.OfficialWebShopBackend
    probe = backend_type(data_root, case_indices=[0], seed=42)
    selection = load_case_selection(
        split_manifest,
        probe.catalog_goals(),
        development_source=development_source,
    )

    def run(
        model_id: str,
        case_ids: tuple[str, ...],
        memory_access: MemoryAccess,
        purpose: RolloutPurpose,
    ) -> RolloutBatch:
        parsed = tuple(_case(case_id) for case_id in case_ids)
        indices = [index for _, index in parsed]
        backend = backend_type(
            data_root,
            case_indices=indices,
            case_splits={index: split for split, index in parsed},
            seed=42,
        )
        result = execute(backend, model_id, case_ids, memory_access, purpose)
        batches = tuple(
            rollout_batch(run, case_ids, memory_entries=result.memory_entries)
            for run in result.all_runs
        )
        if len(batches) > 1:
            return aggregate_evaluation_batches(batches)
        return rollout_batch(result.run, case_ids, trajectories=result.trajectories,
                             metrics=result.metrics, memory_entries=result.memory_entries)

    def run_acquisition(
        model_id: str,
        case_ids: tuple[str, ...],
        memory_access: MemoryAccess,
        attempt_offset: int,
    ) -> RolloutBatch:
        if execute_attempts is None:
            raise RuntimeError("WebShop acquisition attempts executor is not configured")
        parsed = tuple(_case(case_id) for case_id in case_ids)
        indices = [index for _, index in parsed]
        backend = backend_type(
            data_root,
            case_indices=indices,
            case_splits={index: split for split, index in parsed},
            seed=42,
        )
        result = execute_attempts(
            backend,
            model_id,
            case_ids,
            memory_access,
            "acquisition",
            attempts=1,
            attempt_offset=attempt_offset,
            successful_only=False,
        )
        return rollout_batch(
            result.run,
            case_ids,
            trajectories=result.trajectories,
            metrics=result.metrics,
            memory_entries=result.memory_entries,
        )

    return WebshopAdapter.from_selection(
        selection,
        execute=run,
        convert_to_sft=to_sft_examples,
        apply_memory_carry=apply_memory_carry,
        terminal_validation=development_source == "train_product_disjoint",
        execute_acquisition=run_acquisition,
    )
