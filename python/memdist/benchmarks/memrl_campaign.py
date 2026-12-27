"""Run ALFWorld and WebShop via the shared MemRL command runner."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from memdist.benchmarks.alfworld.experiment import (
    AlfworldDynamicMemory,
    AlfworldExperimentBuilder,
    AlfworldInfrastructure,
)
from memdist.benchmarks.alfworld.official import build_official_adapter as build_alfworld
from memdist.benchmarks.alfworld.sft_data import AlfworldSFTContract
from memdist.benchmarks.alfworld.sft_data import extract_episode as extract_alfworld_episode
from memdist.benchmarks.memrl_command import MemRLCommandSession
from memdist.benchmarks.summary import outer_summary, rollout_summary
from memdist.benchmarks.webshop.adapter import WebshopAdapter, WebshopSFTContract
from memdist.benchmarks.webshop.experiment import (
    WebshopDynamicMemory,
    WebshopExperimentBuilder,
    WebshopInfrastructure,
)
from memdist.benchmarks.webshop.official import build_official_adapter as build_webshop
from memdist.benchmarks.webshop.score_acceptance import paired_task_score_acceptance
from memdist.benchmarks.webshop.sft_data import extract_episode as extract_webshop_episode
from memdist.contracts import BenchmarkAdapter, MemoryCarry
from memdist.contracts.base import atomic_write_json
from memdist.core.acquisition import acquire_successful_passk
from memdist.core.campaign import AcquisitionStrategy, OuterExecution, execute_campaign
from memdist.core.memory_carry import retained_entry_count
from memdist.core.outer_loop import initial_state
from memdist.core.paired_advantage import acquire_first_success, acquire_paired_advantage
from memdist.core.workflow import (
    AcceptanceEvaluator,
    Acquisition,
    acquire,
    binary_headroom_acceptance,
)
from memdist.ops.boundary_export import publish_accepted_boundary
from memdist.runtime.model_pool import ShellModelPool
from memdist.runtime.registry import policy_ids
from memdist.sft.h20_trainer import H20TrainingBlock
from memdist.sft.model_trainer import SequentialModelTrainer

POLICY_DEPLOYMENTS = policy_ids(8)

TARGET2_INITIAL_ATTEMPTS = 5
TARGET2_MAX_ATTEMPTS = 10
TARGET2_DIVERSE_PER_CASE = 2
TARGET2_MIN_DISTANCE = 0.1
TARGET2_CASE_BATCH_SIZE = 64


def _required_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")


def _required_model(path: Path) -> None:
    _required_file(path / "config.json", "base model config")


def _plan(args: argparse.Namespace) -> dict[str, object]:
    _required_model(args.base_model)
    for path, label in (
        (args.rollout_python, "rollout Python"),
        (args.sft_python, "SFT Python"),
        (args.memrl_runner, "MemRL benchmark runner"),
        (args.resource_registry, "resource registry"),
        (args.pool_script, "model-pool script"),
        (args.trainer_script, "SFT script"),
    ):
        _required_file(path, label)
    if args.benchmark == "alfworld":
        _required_file(args.alfworld_config, "ALFWorld config")
        _required_file(args.alfworld_manifest, "ALFWorld split manifest")
        panel = {"train_per_outer": 512, "valid": 140, "test": 134}
    else:
        _required_file(args.webshop_split, "WebShop split manifest")
        for path, label in ((args.webshop_data_root, "WebShop data root"),):
            if not path.is_dir():
                raise FileNotFoundError(f"{label} does not exist: {path}")
    webshop_development_source = getattr(args, "webshop_development_source", "valid")
    if args.benchmark == "webshop":
        panel = (
            {
                "train_per_outer": 512,
                "train_control": 128,
                "terminal_valid": 1360,
                "external_test": 109,
            }
            if webshop_development_source == "train_product_disjoint"
            else {
                "train_per_outer": 512,
                "legacy_valid_pool": 490,
                "valid": 128,
                "test": 109,
            }
            if webshop_development_source == "legacy_index_test109"
            else {"train_per_outer": 512, "valid": 128, "test": 109}
        )
    alfworld_dynamic_memory = getattr(args, "alfworld_dynamic_memory", False)
    webshop_dynamic_memory = getattr(args, "webshop_dynamic_memory", False)
    fresh_teacher_a = args.benchmark == "webshop" or bool(
        getattr(args, "alfworld_fresh_teacher_a", False)
    )
    acquisition_strategy = getattr(args, "sft_acquisition", "pass1")
    webshop_score_acceptance = bool(getattr(args, "webshop_score_acceptance", False))
    return {
        "benchmark": args.benchmark,
        "base_model": str(args.base_model),
        "run_root": str(args.run_root),
        "outers": 10,
        "discovery_epochs": 8,
        "teacher_looks": [5, 6, 7, 8],
        "student_looks": [5, 7, 9, 11],
        "teacher_headroom": (
            "(1-base_mean_task_score)/20 (5% score headroom; unrounded)"
            if webshop_score_acceptance
            else (
                f"ceil(base_failures/{getattr(args, 'alfworld_teacher_headroom_denominator', 20)})"
                if args.benchmark == "alfworld"
                else "ceil(base_failures/20)"
            )
        ),
        "student_headroom": (
            "(1-base_mean_task_score)/20 (5% score headroom; unrounded)"
            if webshop_score_acceptance
            else (
                f"ceil(base_failures/{getattr(args, 'alfworld_student_headroom_denominator', 20)})"
                if args.benchmark == "alfworld"
                else "ceil(base_failures/25)"
            )
        ),
        "checkpoint_acceptance": (
            {
                "panel": (
                    "train_product_disjoint:control128"
                    if webshop_development_source == "train_product_disjoint"
                    else "legacy_index_test109:fixed128:seed42"
                    if webshop_development_source == "legacy_index_test109"
                    else "valid:fixed128:seed42"
                ),
                "metric": "paired_mean_task_score",
                "rule": "candidate_recovers_at_least_score_headroom_fraction",
                "headroom_denominator": 20,
                "rounding": "none; compare math.fsum values",
                "binary_success_veto": False,
                "valid_cases_used_for_selection": (
                    0 if webshop_development_source == "train_product_disjoint" else 128
                ),
                "test_cases_used_for_selection": 0,
            }
            if webshop_score_acceptance
            else {"metric": "paired_binary_success_headroom"}
        ),
        "memory_prune_fraction": 0.5 if args.benchmark == "alfworld" else 0.2,
        "sft_max_length": args.sft_max_length,
        "sft_acquisition": (
            {"strategy": "pass1", "attempts_per_case": 1}
            if acquisition_strategy == "pass1"
            else {
                "strategy": "first_success",
                "success_only": True,
                "teacher_max_attempts_per_case": 10,
                "max_trajectories_per_case": 1,
                "require_memory": True,
                "compare_parent": False,
            }
            if acquisition_strategy == "first_success"
            else (
                {
                    "strategy": "paired_advantage_weighted_teacher",
                    "student_attempts_per_case": 1,
                    "student_reward_ceiling": 1.0,
                    "teacher_max_attempts_per_case": 10,
                    "teacher_stop_policy": getattr(
                        args, "alfworld_awt_teacher_stop_policy", "usable_positive"
                    ),
                    "reward": (
                        "continuous_task_score"
                        if args.benchmark == "webshop"
                        else "binary_success"
                    ),
                    "criterion": "strict_teacher_reward_gt_student_reward",
                    **(
                        {
                            "minimum_teacher_reward": getattr(
                                args, "webshop_awt_min_teacher_score", None
                            )
                        }
                        if args.benchmark == "webshop"
                        else {}
                    ),
                }
                if acquisition_strategy == "awt"
                else {
                    "strategy": "target2",
                    "success_only": True,
                    "initial_attempts": TARGET2_INITIAL_ATTEMPTS,
                    "max_attempts": TARGET2_MAX_ATTEMPTS,
                    "target_diverse_per_case": TARGET2_DIVERSE_PER_CASE,
                    "min_action_distance": TARGET2_MIN_DISTANCE,
                    "case_batch_size": TARGET2_CASE_BATCH_SIZE,
                }
            )
        ),
        "fresh_teacher_a": fresh_teacher_a,
        "dynamic_memory": (
            {
                "max_count": 5,
                "min_similarity": args.alfworld_memory_min_similarity,
                "score_margin": args.alfworld_memory_score_margin,
            }
            if args.benchmark == "alfworld" and alfworld_dynamic_memory
            else {
                "max_count": args.webshop_memory_max_count,
                "min_similarity": args.webshop_memory_min_similarity,
                "score_margin": args.webshop_memory_score_margin,
                "min_selected_count": args.webshop_memory_min_selected_count,
            }
            if args.benchmark == "webshop" and webshop_dynamic_memory
            else None
        ),
        "panel": panel,
        "control_panel_source": (
            webshop_development_source if args.benchmark == "webshop" else "benchmark_default"
        ),
        "terminal_evaluation": (
            {
                "split": "valid"
                if webshop_development_source == "train_product_disjoint"
                else "test",
                "cases": 1360 if webshop_development_source == "train_product_disjoint" else 109,
                "protocols": (
                    ["lineage_plain_max30", "matched_horizon_plain_max15"]
                    if webshop_development_source == "train_product_disjoint"
                    else [f"lineage_plain_max{getattr(args, 'webshop_max_steps', 15)}"]
                ),
                "sealed_until": "terminal_student",
            }
            if args.benchmark == "webshop"
            else {"split": "test", "cases": 134}
        ),
        "policy_replicas": list(getattr(args, "policy_deployments", POLICY_DEPLOYMENTS)),
        "embedding": "qwen_embedding_v1",
        "boundary_export_root": (
            str(args.boundary_export_root)
            if getattr(args, "boundary_export_root", None) is not None
            else None
        ),
    }


def _session(
    args: argparse.Namespace,
    pool: ShellModelPool,
    *,
    root: Path | None = None,
    webshop_max_steps: int | None = None,
) -> MemRLCommandSession:
    if webshop_max_steps is None:
        webshop_max_steps = int(getattr(args, "webshop_max_steps", 15))
    deployments = getattr(args, "policy_deployments", POLICY_DEPLOYMENTS)
    capacity = getattr(args, "replica_capacity", 8)
    batch_size = getattr(args, "episode_batch_size", 64)
    common = {
        "python": args.rollout_python,
        "runner": args.memrl_runner,
        "root": args.run_root if root is None else root,
        "prepare_model": pool.ensure,
    }
    if args.benchmark == "alfworld":
        dynamic_memory = None
        batch_runner_args: tuple[str, ...] = ()
        if args.alfworld_dynamic_memory:
            dynamic_memory = AlfworldDynamicMemory(
                min_similarity=args.alfworld_memory_min_similarity,
                score_margin=args.alfworld_memory_score_margin,
            )
            batch_runner_args = (
                "--alfworld-dynamic-memory-score-margin",
                str(dynamic_memory.score_margin),
            )
        infrastructure = AlfworldInfrastructure(
            deployment_id=deployments[0],
            deployment_pool_ids=deployments,
            embedding_deployment_id="qwen_embedding_v1",
            replica_capacity=capacity,
            episode_batch_size=batch_size,
        )
        return MemRLCommandSession(
            **common,
            runner_args=(
                "--alfworld-config",
                str(args.alfworld_config),
                "--resource-registry",
                str(args.resource_registry),
                "--credential-source-dir",
                str(args.credential_source_dir),
            ),
            build_config=AlfworldExperimentBuilder(
                infrastructure,
                dynamic_memory=dynamic_memory,
            ),
            sft_contract=AlfworldSFTContract(),
            episode_extractor=extract_alfworld_episode,
            batch_runner_args=batch_runner_args,
            runner_environment={
                "MEMDIST_ALFWORLD_MEMORY_DEDUPLICATE": (
                    "1" if getattr(args, "alfworld_memory_injection_deduplicate", False) else "0"
                ),
            },
        )
    dynamic_memory = None
    batch_runner_args = ()
    if args.webshop_dynamic_memory:
        dynamic_memory = WebshopDynamicMemory(
            max_count=args.webshop_memory_max_count,
            min_similarity=args.webshop_memory_min_similarity,
            score_margin=args.webshop_memory_score_margin,
            min_selected_count=args.webshop_memory_min_selected_count,
        )
        batch_runner_args = (
            "--webshop-dynamic-memory-score-margin",
            str(dynamic_memory.score_margin),
            "--webshop-dynamic-memory-min-selected-count",
            str(dynamic_memory.min_selected_count),
        )
    infrastructure = WebshopInfrastructure(
        deployment_id=deployments[0],
        deployment_pool_ids=deployments,
        embedding_deployment_id="qwen_embedding_v1",
        budget_profile_id="full_l1_32k_v1",
        replica_capacity=capacity,
        episode_batch_size=batch_size,
    )
    return MemRLCommandSession(
        **common,
        runner_args=(
            "--data-root",
            str(args.webshop_data_root),
            "--resource-registry",
            str(args.resource_registry),
            "--credential-source-dir",
            str(args.credential_source_dir),
        ),
        build_config=WebshopExperimentBuilder(
            infrastructure,
            max_steps=webshop_max_steps,
            dynamic_memory=dynamic_memory,
            prompt_contract=getattr(
                args, "webshop_prompt_contract", "plain_thought_action_v1"
            ),
            thinking_enabled=getattr(args, "webshop_thinking_enabled", False),
            reflection_thinking_enabled=getattr(
                args, "reflection_thinking_enabled", False
            ),
            action_max_output_tokens=getattr(
                args, "webshop_action_max_output_tokens", 512
            ),
            evaluation_replicates=getattr(args, "webshop_evaluation_replicates", 3),
        ),
        sft_contract=WebshopSFTContract(),
        episode_extractor=extract_webshop_episode,
        batch_runner_args=batch_runner_args,
        runner_environment={
            "MEMDIST_WEBSHOP_FAILED_MEMORY_VIEW": getattr(args, "webshop_memory_view", "stored"),
        },
    )


def _adapter(args: argparse.Namespace, session: MemRLCommandSession) -> BenchmarkAdapter:
    if args.benchmark == "alfworld":
        return build_alfworld(
            config_path=args.alfworld_config,
            control_manifest=args.alfworld_manifest,
            execute=session.execute,
            execute_attempts=session.execute_attempts,
            apply_memory_carry=session.carry_memory,
            teacher_headroom_denominator=getattr(args, "alfworld_teacher_headroom_denominator", 20),
            student_headroom_denominator=getattr(args, "alfworld_student_headroom_denominator", 20),
        )
    return build_webshop(
        data_root=args.webshop_data_root,
        split_manifest=args.webshop_split,
        execute=session.execute,
        execute_attempts=session.execute_attempts,
        apply_memory_carry=session.carry_memory,
        development_source=getattr(args, "webshop_development_source", "valid"),
    )


def _acquisition_strategy(
    args: argparse.Namespace,
    session: MemRLCommandSession,
) -> AcquisitionStrategy:
    """Select paired AWT or an explicitly requested legacy acquisition."""

    strategy = getattr(args, "sft_acquisition", "pass1")
    if strategy == "pass1":
        return acquire
    if strategy == "first_success":
        if args.benchmark not in {"alfworld", "webshop"}:
            raise ValueError("first_success is available only for ALFWorld and WebShop")

        def first_success(
            adapter: BenchmarkAdapter, *, model_id: str, data_index: int
        ) -> Acquisition:
            return acquire_first_success(
                adapter,
                model_id=model_id,
                data_index=data_index,
                stop_on_native_success=(
                    args.benchmark == "alfworld"
                    and getattr(args, "alfworld_awt_teacher_stop_policy", "usable_positive")
                    == "first_success"
                ),
            )

        return first_success
    if strategy == "awt":
        benchmark = getattr(args, "benchmark", None)
        if benchmark != "webshop":

            def benchmark_awt(
                adapter: BenchmarkAdapter,
                *,
                model_id: str,
                data_index: int,
            ) -> Acquisition:
                return acquire_paired_advantage(
                    adapter,
                    model_id=model_id,
                    data_index=data_index,
                    student_reward_ceiling=1.0 if benchmark == "alfworld" else None,
                    teacher_stop_policy=getattr(
                        args, "alfworld_awt_teacher_stop_policy", "usable_positive"
                    ),
                )

            return benchmark_awt

        def webshop_awt(
            adapter: BenchmarkAdapter,
            *,
            model_id: str,
            data_index: int,
        ) -> Acquisition:
            return acquire_paired_advantage(
                adapter,
                model_id=model_id,
                data_index=data_index,
                student_reward_ceiling=1.0,
                minimum_teacher_reward=getattr(
                    args, "webshop_awt_min_teacher_score", None
                ),
            )

        return webshop_awt
    if strategy != "target2":
        raise ValueError(f"unknown SFT acquisition strategy: {strategy}")

    def target2(
        adapter: BenchmarkAdapter,
        *,
        model_id: str,
        data_index: int,
    ) -> Acquisition:
        requested = adapter.discovery_cases(data_index)
        distance_options = {}
        diversity_spec = getattr(adapter, "acquisition_diversity", None)
        if diversity_spec is not None:
            distance_options["trajectory_distance"] = diversity_spec.trajectory_distance
        result = acquire_successful_passk(
            session,
            model_id=model_id,
            case_ids=requested,
            initial_attempts=TARGET2_INITIAL_ATTEMPTS,
            max_attempts=TARGET2_MAX_ATTEMPTS,
            # Keep orchestration chunks independent from the rollout concurrency.
            # For example, the measured MoE profile uses episode_batch_size=32,
            # while one acquisition runner still covers 64 cases in two waves.
            case_batch_size=TARGET2_CASE_BATCH_SIZE,
            collect_all_successes=False,
            target_diverse_per_case=TARGET2_DIVERSE_PER_CASE,
            min_diverse_distance=TARGET2_MIN_DISTANCE,
            **distance_options,
        )
        selected = result.selected_trajectories
        examples = adapter.to_sft_examples(selected)
        selected_per_case = Counter(record.case_id for record in selected)
        phases = tuple(
            {
                "attempt_offset": phase.attempt_offset,
                "attempts": phase.attempts,
                "requested_cases": len(phase.requested_case_ids),
                "successful_trajectories": len(phase.successful_trajectories),
            }
            for phase in result.phases
        )
        receipt = {
            "strategy": "target2",
            "success_only": True,
            "initial_attempts": TARGET2_INITIAL_ATTEMPTS,
            "max_attempts": TARGET2_MAX_ATTEMPTS,
            "attempts_executed": max(
                phase.attempt_offset + phase.attempts for phase in result.phases
            ),
            "target_diverse_per_case": TARGET2_DIVERSE_PER_CASE,
            "min_action_distance": TARGET2_MIN_DISTANCE,
            "requested_cases": len(requested),
            "rollout_episodes": sum(
                len(phase.requested_case_ids) * phase.attempts for phase in result.phases
            ),
            "coverage_at_initial_k": len(result.initial_k_checkpoint.successful_case_ids),
            "coverage_at_max_k": len(result.successful_case_ids),
            "failed_at_max_k": len(result.failed_case_ids),
            "observed_successful_trajectories": len(result.successful_trajectories),
            "selected_trajectories": len(selected),
            "selected_cases": len(selected_per_case),
            "selected_policy_decisions": len(examples),
            "selected_trajectories_per_case": {
                str(count): frequency
                for count, frequency in sorted(Counter(selected_per_case.values()).items())
            },
            "phases": phases,
        }
        if diversity_spec is not None:
            receipt["diversity"] = diversity_spec.receipt_label
            receipt[diversity_spec.threshold_receipt_key] = receipt.pop("min_action_distance")
        return Acquisition(examples=examples, receipt=receipt)

    return target2


def _acceptance_evaluator(args: argparse.Namespace) -> AcceptanceEvaluator:
    if bool(getattr(args, "webshop_score_acceptance", False)):
        return paired_task_score_acceptance
    return binary_headroom_acceptance


def run(
    args: argparse.Namespace,
    *,
    session_factory: Callable[[argparse.Namespace, ShellModelPool], MemRLCommandSession] = _session,
) -> dict[str, object]:
    args.run_root.mkdir(parents=True, exist_ok=False)
    pool = ShellModelPool(
        ("bash", str(args.pool_script), "start"),
        ("bash", str(args.pool_script), "stop"),
        prestarted_model_id=(str(args.base_model) if args.pool_prestarted else None),
    )
    session = session_factory(args, pool)
    adapter = _adapter(args, session)
    acquisition_strategy = _acquisition_strategy(args, session)
    acceptance_evaluator = _acceptance_evaluator(args)
    trainer = SequentialModelTrainer(
        H20TrainingBlock(
            script=args.trainer_script,
            root=args.run_root / "sft",
            python=args.sft_python,
            stop_inference=pool.stop,
            max_length=args.sft_max_length,
            gpus=getattr(args, "sft_gpus", "0,1,2,3,4,5,6,7"),
            master_port=getattr(args, "sft_master_port", 29823),
            learning_rate=getattr(args, "sft_learning_rate", 4e-6),
            parameter_storage_dtype=getattr(args, "sft_parameter_storage_dtype", "bf16"),
            causal_conv_backend=getattr(args, "sft_causal_conv_backend", "auto"),
        )
    )
    progress = args.run_root / "progress.jsonl"

    def on_outer(execution: OuterExecution) -> None:
        summary = outer_summary(execution)
        with progress.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(summary, ensure_ascii=False) + "\n")
        export_root = getattr(args, "boundary_export_root", None)
        if execution.result.outcome == "STUDENT_ACCEPTED" and export_root is not None:
            memory = session.memory_source
            if memory is None:
                raise ValueError("accepted boundary has no Memory source to export")
            next_state = execution.next_state
            publish_accepted_boundary(
                export_root=export_root,
                accepted_update=next_state.accepted_updates,
                outer_iteration=(
                    next_state.outer_iteration
                    if hasattr(next_state, "outer_iteration")
                    else next_state.outers_run
                ),
                model_id=execution.result.promoted_model_id,
                memory=memory,
                receipt={
                    "benchmark": args.benchmark,
                    "development_source": getattr(
                        args, "webshop_development_source", "benchmark_default"
                    ),
                    "outer": summary,
                },
            )
        print(json.dumps(summary, ensure_ascii=False), flush=True)

    try:
        campaign_state = initial_state(
            base_model_id=str(args.base_model),
            campaign_max_outers=getattr(args, f"{args.benchmark}_max_outers", 10),
        )
        selection = None
        final_model_selection = getattr(args, "final_model_selection", "last_accepted")
        if final_model_selection == "valid_peak":
            from memdist.ops.valid_selection import execute_valid_peak_campaign

            result, selection = execute_valid_peak_campaign(
                campaign_state,
                adapter=adapter, trainer=trainer, on_outer=on_outer,
                reuse_teacher_baseline=False,
                acquisition_strategy=acquisition_strategy,
                acceptance_evaluator=acceptance_evaluator,
                on_selection=lambda value: atomic_write_json(
                    args.run_root / "final-selection.json", value
                ),
            )
        else:
            result = execute_campaign(
                campaign_state,
                adapter=adapter, trainer=trainer, on_outer=on_outer,
                reuse_teacher_baseline=False,
                acquisition_strategy=acquisition_strategy,
                acceptance_evaluator=acceptance_evaluator,
            )
        selected_model_id = (
            str(selection["selected_model_id"]) if selection is not None
            else result.stop.final_model_id
        )
        final_test = result.final_test
        final_key = (
            "final_validation"
            if isinstance(adapter, WebshopAdapter) and adapter.terminal_evaluation_split == "valid"
            else "final_test"
        )
        terminal_summary: object = rollout_summary(final_test)
        if (
            final_test is not None
            and isinstance(adapter, WebshopAdapter)
            and adapter.terminal_evaluation_split == "valid"
        ):
            matched_session = _session(
                args,
                pool,
                root=args.run_root / "terminal-matched-plain-max15",
                webshop_max_steps=15,
            )
            matched_adapter = _adapter(args, matched_session)
            matched = matched_adapter.rollout(
                model_id=selected_model_id,
                case_ids=matched_adapter.test_cases(),
                memory_access="none",
                purpose="test",
            )
            terminal_summary = {
                "lineage_plain_max30": rollout_summary(final_test),
                "matched_horizon_plain_max15": rollout_summary(matched),
            }
        document = {
            "benchmark": args.benchmark,
            "stop": result.stop.model_dump(mode="json"),
            "outer_results": [item.model_dump(mode="json") for item in result.outer_results],
            "selected_model_id": selected_model_id,
            "final_model_selection": final_model_selection,
            "final_model_source": "base" if selected_model_id == str(args.base_model) else "student",
            "final_selection": selection,
            final_key: terminal_summary,
        }
        (args.run_root / "result.json").write_text(
            json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return document
    finally:
        pool.stop()


def smoke(args: argparse.Namespace) -> dict[str, object]:
    """Exercise one real case through every environment-side operation."""

    args.run_root.mkdir(parents=True, exist_ok=False)
    pool = ShellModelPool(
        ("bash", str(args.pool_script), "start"),
        ("bash", str(args.pool_script), "stop"),
    )
    session = _session(args, pool)
    adapter = _adapter(args, session)
    model_id = str(args.base_model)
    first_train = adapter.discovery_cases(0)[:1]
    next_train = adapter.discovery_cases(1)[:1]
    control = adapter.development_cases()[:1]

    class SmokeAcquisitionAdapter:
        """Limit either acquisition strategy to the smoke case."""

        def discovery_cases(self, data_index: int) -> tuple[str, ...]:
            assert data_index == 0
            return first_train

        def __getattr__(self, name: str) -> object:
            return getattr(adapter, name)

    try:
        discovery = adapter.rollout(
            model_id=model_id,
            case_ids=first_train,
            memory_access="read_write",
            purpose="discovery",
        )
        base = adapter.rollout(
            model_id=model_id,
            case_ids=control,
            memory_access="none",
            purpose="teacher",
        )
        memory = adapter.rollout(
            model_id=model_id,
            case_ids=control,
            memory_access="read_only",
            purpose="teacher",
        )
        acquisition = _acquisition_strategy(args, session)(
            SmokeAcquisitionAdapter(),  # type: ignore[arg-type]
            model_id=model_id,
            data_index=0,
        )
        examples = acquisition.examples
        source_entries = discovery.memory_entries or 0
        prune_fraction = adapter.memory_prune_fraction
        adapter.carry_memory(
            MemoryCarry(
                source_entries=source_entries,
                retained_entries=retained_entry_count(
                    source_entries, prune_fraction=prune_fraction
                ),
                prune_fraction=prune_fraction,
                reset_utilities=True,
                reset_visit_counts=True,
                reset_retrieval_state=True,
            )
        )
        carried = adapter.rollout(
            model_id=model_id,
            case_ids=next_train,
            memory_access="read_write",
            purpose="discovery",
        )
        document = {
            "benchmark": args.benchmark,
            "discovery_successes": discovery.outcomes.successes,
            "teacher_a_successes": base.outcomes.successes,
            "teacher_c_successes": memory.outcomes.successes,
            "sft_examples": len(examples),
            "acquisition": dict(acquisition.receipt),
            "memory_before_carry": source_entries,
            "memory_after_next_discovery": carried.memory_entries,
        }
        (args.run_root / "smoke-result.json").write_text(
            json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return document
    finally:
        pool.stop()
