#!/usr/bin/env python3
"""Run ScienceWorld through the existing MemDist core, AWT, and SFT ports.

No separate outer state machine is implemented here: the core owns five-to-eight
passes on one fixed outer batch, teacher checks, AWT, and student acceptance.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
from pathlib import Path

from memdist.benchmarks.evaluation import aggregate_evaluation_batches
from memdist.benchmarks.memrl_command import MemRLCommandSession
from memdist.benchmarks.scienceworld.acquisition import (
    acquire_scienceworld_paired_advantage,
    native_floor_to_reward,
)
from memdist.benchmarks.scienceworld.adapter import ScienceWorldAdapter
from memdist.benchmarks.scienceworld.experiment import ScienceWorldExperimentBuilder
from memdist.benchmarks.scienceworld.final_selection import (
    ControlSuccessSelection,
    execute_success_peak_campaign,
)
from memdist.benchmarks.scienceworld.report import rollout_batch
from memdist.benchmarks.scienceworld.selection import load_selection
from memdist.benchmarks.scienceworld.sft_data import (
    ScienceWorldSFTContract,
    extract_episode,
    scienceworld_to_sft_examples,
)
from memdist.benchmarks.summary import outer_summary, rollout_summary
from memdist.benchmarks.webshop.score_acceptance import paired_task_score_acceptance
from memdist.config import RunConfig, asset_root
from memdist.core import (
    FIRST_TEACHER_AUDIT_EPOCH,
    MAX_DISCOVERY_EPOCHS,
    STUDENT_CHECK_EPOCHS,
)
from memdist.core.campaign import execute_campaign
from memdist.core.outer_loop import initial_state
from memdist.runtime.model_pool import ShellModelPool
from memdist.sft.h20_trainer import H20TrainingBlock
from memdist.sft.model_trainer import SequentialModelTrainer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-config", type=Path, required=True)
    parser.add_argument("--selection-plan", type=Path, required=True)
    parser.add_argument("--training-seed", type=int, default=42)
    parser.add_argument("--evaluation-seed", type=int, default=42)
    parser.add_argument("--sft-seed", type=int)
    parser.add_argument(
        "--final-model-selection",
        choices=("last_accepted", "valid_success_peak"),
        default="last_accepted",
    )
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument(
        "--memrl-runner", type=Path, default=Path(__file__).with_name("batch_entry.py")
    )
    parser.add_argument(
        "--trainer-script", type=Path, default=asset_root() / "scripts/scienceworld/train_block.sh"
    )
    parser.add_argument("--scienceworld-jar")
    parser.add_argument(
        "--memory-presentation",
        choices=("full", "compact", "evidence_full", "outcome_evidence"),
        default="full",
    )
    parser.add_argument(
        "--apply-memory-config",
        action="store_true",
        help="use the configured memory settings instead of legacy defaults",
    )
    parser.add_argument("--history-mode", choices=("recent", "full"), default="full")
    parser.add_argument(
        "--awt-min-teacher-native-score",
        type=float,
        default=None,
        help="optional ScienceWorld SFT source floor in native points [0,100]; default off",
    )
    parser.add_argument("--run", action="store_true", help="otherwise only print the real plan")
    args = parser.parse_args(argv)
    if (
        args.training_seed < 0
        or args.evaluation_seed < 0
        or (args.sft_seed is not None and args.sft_seed < 0)
    ):
        parser.error("ScienceWorld seeds must be non-negative")
    sft_seed = args.training_seed if args.sft_seed is None else args.sft_seed
    try:
        minimum_teacher_reward = native_floor_to_reward(args.awt_min_teacher_native_score)
    except ValueError as error:
        parser.error(str(error))
    runtime_json = args.runtime_config.read_text()
    config = RunConfig.model_validate_json(runtime_json)
    if config.benchmark != "scienceworld" or config.resolved_sft_acquisition != "awt":
        raise ValueError("ScienceWorld entrypoint requires benchmark=scienceworld, acquisition=awt")
    selection = load_selection(args.selection_plan)
    experiment_builder = ScienceWorldExperimentBuilder(
        config.runtime.episode_batch_size,
        memory=config.memory if args.apply_memory_config else None,
        action_max_output_tokens=config.runtime.action_max_output_tokens,
        training_seed=args.training_seed,
        evaluation_seed=args.evaluation_seed,
    )
    plan = {
        "benchmark": "scienceworld",
        "algorithm": "shared_memdist_awt",
        "base_model": str(config.model),
        "data_roles": {
            "train_pool": len(selection.train),
            "control": len(selection.control),
            "test": len(selection.test),
        },
        "outer_batches": [list(batch) for batch in selection.discovery_batches],
        "seeds": {
            "training": args.training_seed,
            "evaluation": args.evaluation_seed,
            "sft": sft_seed,
            "selection_schedule": "unchanged selection-plan per_epoch_case_ids",
        },
        "final_model_selection": args.final_model_selection,
        "same_outer_cases_reused_for_every_discovery_pass": True,
        "first_teacher_audit_after_pass": FIRST_TEACHER_AUDIT_EPOCH,
        "max_discovery_passes_per_outer": MAX_DISCOVERY_EPOCHS,
        "max_outers": 10,
        "early_stop": "existing core two consecutive outers without accepted student",
        "control_and_test_replicates": 3,
        "teacher_student_acceptance": "existing paired_task_score_acceptance",
        "gate_score_mapping": "(native_signed_task_score + 100) / 200; no clipping",
        "native_headroom_equivalence": "gain >= (100 - base_mean) / 20",
        "awt_reward": "native_signed_task_score / 100",
        "memory_presentation": args.memory_presentation,
        "memory_settings": experiment_builder.resolved_memory_settings,
        "history_mode": args.history_mode,
        "history_turns": 2 if args.history_mode == "recent" else None,
        "student_attempts_per_case": 1,
        "teacher_max_attempts_per_case": 10,
        "awt_min_teacher_native_score": args.awt_min_teacher_native_score,
        "awt_min_teacher_reward": minimum_teacher_reward,
        "teacher_stops_after_first_usable_positive_pair": minimum_teacher_reward is None,
        "teacher_stops_after_first_usable_pair_meeting_floor": minimum_teacher_reward is not None,
        "student_checkpoint_epochs": list(STUDENT_CHECK_EPOCHS),
        "sft_max_length": config.sft_max_length,
        "action_max_output_tokens": config.runtime.action_max_output_tokens,
        "core_algorithm_unchanged": True,
        "student_reward_ceiling": 1.0,
    }
    print(json.dumps(plan, ensure_ascii=False), flush=True)
    if not args.run:
        return 0
    args.run_root.mkdir(parents=True, exist_ok=False)
    (args.run_root / "config.json").write_text(runtime_json)
    plan["sft_parameter_storage_dtype"] = config.runtime.sft_parameter_storage_dtype
    (args.run_root / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    selection_tracker = (
        ControlSuccessSelection(
            args.run_root / "final_selection.json", str(config.model), len(selection.control)
        )
        if args.final_model_selection == "valid_success_peak"
        else None
    )
    os.environ["MEMDIST_RUNTIME_CONFIG"] = str(args.runtime_config)
    python = Path(config.runtime.python)
    pool = ShellModelPool(
        (str(python), "-m", "memdist.runtime.pool", "start"),
        (str(python), "-m", "memdist.runtime.pool", "stop"),
    )
    contract = ScienceWorldSFTContract({case.case_id: case.task_name for case in selection.train})
    runner_args = [
        "--selection-plan",
        str(args.selection_plan),
        "--resource-registry",
        str(config.runtime_dir / "resources.json"),
        "--credential-root",
        str(config.runtime_dir / "credentials"),
        "--memory-presentation",
        args.memory_presentation,
        "--history-mode",
        args.history_mode,
        "--policy-replicas",
        str(config.runtime.policy_replica_count),
        "--replica-capacity",
        str(config.runtime.replica_capacity),
    ]
    if args.scienceworld_jar:
        runner_args += ["--scienceworld-jar", args.scienceworld_jar]
    session = MemRLCommandSession(
        python=python,
        runner=args.memrl_runner,
        root=args.run_root / "memrl",
        runner_args=runner_args,
        build_config=experiment_builder,
        sft_contract=contract,
        prepare_model=pool.ensure,
        episode_extractor=extract_episode,
    )

    def normalized(result, cases):
        batches = tuple(
            rollout_batch(run, cases, memory_entries=result.memory_entries)
            for run in result.all_runs
        )
        if len(batches) == 1:
            return rollout_batch(
                result.run,
                cases,
                trajectories=result.trajectories,
                memory_entries=result.memory_entries,
                metrics=result.metrics,
            )
        aggregate = aggregate_evaluation_batches(batches)
        metrics = dict(aggregate.metrics)
        scores = tuple(200 * value - 100 for value in metrics["task_scores"])
        metrics["native_task_scores"] = scores
        metrics["normalized_task_scores"] = tuple(value / 100 for value in scores)
        metrics["mean_native_task_score"] = math.fsum(scores) / len(scores)
        metrics["replicate_mean_native_task_scores"] = tuple(
            200 * value - 100 for value in metrics["replicate_task_scores"]
        )
        return dataclasses.replace(aggregate, metrics=metrics)

    def execute(model_id, cases, memory_access, purpose):
        batch = normalized(session.execute(None, model_id, cases, memory_access, purpose), cases)
        if selection_tracker is not None:
            if (
                purpose == "teacher"
                and memory_access == "none"
                and str(model_id) == str(config.model)
            ):
                selection_tracker.observe(model_id, batch, source="base")
            elif purpose == "student" and memory_access == "none":
                selection_tracker.observe(model_id, batch, source="student")
        return batch

    def execute_acquisition(model_id, cases, memory_access, attempt_offset):
        result = session.execute_attempts(
            None,
            model_id,
            cases,
            memory_access,
            "acquisition",
            attempts=1,
            attempt_offset=attempt_offset,
            successful_only=False,
        )
        return normalized(result, cases)

    adapter = ScienceWorldAdapter(
        discovery_batches=selection.discovery_batches,
        control_panel=tuple(case.case_id for case in selection.control),
        test_panel=tuple(case.case_id for case in selection.test),
        execute=execute,
        execute_acquisition=execute_acquisition,
        convert_to_sft=scienceworld_to_sft_examples,
        apply_memory_carry=session.carry_memory,
    )
    trainer = SequentialModelTrainer(
        H20TrainingBlock(
            script=args.trainer_script,
            root=args.run_root / "sft",
            python=Path(config.runtime.sft_python),
            stop_inference=pool.stop,
            gpus=",".join(map(str, config.runtime.gpus)),
            max_length=config.sft_max_length,
            learning_rate=config.runtime.sft_learning_rate,
            master_port=config.runtime.sft_master_port,
            parameter_storage_dtype=config.runtime.sft_parameter_storage_dtype,
            seed=sft_seed,
        )
    )

    def on_outer(execution):
        summary = outer_summary(execution)
        with (args.run_root / "progress.jsonl").open("a") as stream:
            stream.write(json.dumps(summary, ensure_ascii=False) + "\n")
        print(json.dumps(summary, ensure_ascii=False), flush=True)

    def acquire(adapter, *, model_id, data_index):
        return acquire_scienceworld_paired_advantage(
            adapter,
            model_id=model_id,
            data_index=data_index,
            minimum_teacher_native_score=args.awt_min_teacher_native_score,
        )

    try:
        campaign_args = {
            "adapter": adapter,
            "trainer": trainer,
            "on_outer": on_outer,
            "reuse_teacher_baseline": False,
            "acquisition_strategy": acquire,
            "acceptance_evaluator": paired_task_score_acceptance,
        }
        state = initial_state(base_model_id=str(config.model), campaign_max_outers=10)
        if selection_tracker is None:
            result = execute_campaign(state, **campaign_args)
        else:
            result = execute_success_peak_campaign(
                state, tracker=selection_tracker, **campaign_args
            )
        selected_model_id = (
            selection_tracker.selected_model_id
            if selection_tracker is not None
            else result.stop.final_model_id
        )
        final = {
            "status": "complete",
            "stop": result.stop.model_dump(mode="json"),
            "outer_results": [row.model_dump(mode="json") for row in result.outer_results],
            "selected_model_id": selected_model_id,
            "final_model_selection": args.final_model_selection,
            "final_model_source": "base"
            if Path(selected_model_id).resolve() == config.model.resolve()
            else "student",
            "final_selection": json.loads(selection_tracker.path.read_text())
            if selection_tracker is not None
            else None,
            "final_test": rollout_summary(result.final_test),
        }
        with (args.run_root / "result.json").open("x") as stream:
            json.dump(final, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    finally:
        pool.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
