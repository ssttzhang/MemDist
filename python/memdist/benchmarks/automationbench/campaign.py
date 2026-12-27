"""AutomationBench entry point using the unchanged MemDist campaign and AWT."""

from __future__ import annotations

import json
import os
import time
from functools import partial
from pathlib import Path

from memdist.benchmarks.scienceworld.final_selection import ControlSuccessSelection
from memdist.benchmarks.summary import outer_summary, rollout_summary
from memdist.benchmarks.webshop.score_acceptance import paired_task_score_acceptance
from memdist.config import RunConfig
from memdist.contracts.base import atomic_write_json
from memdist.core.campaign import execute_campaign, run_campaign
from memdist.core.outer_loop import CampaignStop, initial_state
from memdist.core.paired_advantage import acquire_paired_advantage
from memdist.core.workflow import final_test
from memdist.runtime.model_pool import ShellModelPool
from memdist.runtime.registry import prepare_runtime
from memdist.sft.h20_trainer import H20TrainingBlock
from memdist.sft.model_trainer import SequentialModelTrainer

from .adapter import AutomationBenchAdapter
from .data import load_split, select_cases
from .recovery import prepare_recovery
from .retention import prune_sft_payloads
from .session import AutomationBenchSession
from .sft_data import to_sft_examples


def _selection_executor(execute, tracker, control_panel, publish):
    """Observe complete no-Memory Valid results before training can continue."""
    def measured(model_id, cases, access, purpose):
        batch = execute(model_id, cases, access, purpose)
        source = None
        if access == "none" and purpose == "student":
            source = "student"
        elif (access == "none" and purpose == "teacher"
              and str(Path(model_id).resolve()) == tracker.base_model_id):
            source = "base"
        if source is not None:
            if (tuple(cases) != tuple(control_panel)
                    or batch.outcomes.case_ids != tuple(control_panel)
                    or batch.metrics.get("validation_replicates") != 3):
                raise ValueError("AutomationBench selection requires complete three-seed Valid")
            tracker.observe(model_id, batch, source=source)
            publish(model_id if source == "student" else None)
        return batch
    return measured


def run(config: RunConfig) -> dict[str, object]:
    settings = config.automationbench
    if settings is None or config.resolved_sft_acquisition != "awt":
        raise ValueError("AutomationBench integration requires explicit AWT settings")
    convert_sft = partial(
        to_sft_examples, strip_tool_call_thought=settings.sft_strip_tool_call_thought,
    )
    split = load_split(settings.split_manifest)
    selection = select_cases(split, max_outers=settings.max_outers,
                             train_per_outer=settings.train_per_outer,
                             control_size=settings.control_size, seed=settings.seed)
    config.output_dir.mkdir(parents=True, exist_ok=False)
    runtime_config = prepare_runtime(config)
    os.environ["MEMDIST_RUNTIME_CONFIG"] = str(runtime_config)
    os.environ["MEMDIST_RUNTIME_PYTHON"] = config.runtime.python
    atomic_write_json(config.output_dir / "config.json", config.model_dump(mode="json"))
    plan = {**config.method_summary(), "discovery_batches": selection.discovery_batches,
            "control_panel": selection.control_panel, "test_panel": selection.test_panel,
            "terminal_test": settings.terminal_test,
            "large_artifacts": "GPU-local only", "auxiliary_model_policy": "current_policy_local"}
    atomic_write_json(config.output_dir / "plan.json", plan)
    if settings.records_dir is not None:
        atomic_write_json(settings.records_dir / "config.json", config.model_dump(mode="json"))
        atomic_write_json(settings.records_dir / "plan.json", plan)
    pool = ShellModelPool(
        (config.runtime.python, "-m", "memdist.runtime.pool", "start"),
        (config.runtime.python, "-m", "memdist.runtime.pool", "stop"),
    )
    started = time.monotonic()
    session = None
    result: dict[str, object] = {}
    try:
        recovery = prepare_recovery(config, selection)
        session = AutomationBenchSession(config, pool, selection.train_case_ids)
        session.recovery = recovery
        if recovery is not None:
            session.run_id = recovery.run_id
        tracker = None
        execute = session.execute
        if config.final_model_selection == "valid_peak":
            tracker = ControlSuccessSelection(
                config.output_dir / "selection.json", str(config.model), len(selection.control_panel)
            )
            latest_model_id = str(config.model)

            def publish_selection(latest=None):
                nonlocal latest_model_id
                if latest is not None:
                    latest_model_id = latest
                report = json.loads(tracker.path.read_text())
                report.update(latest_model_id=latest_model_id,
                              protected_model_ids=list(dict.fromkeys([
                                  tracker.selected_model_id, latest_model_id,
                              ])))
                # The SFT runner retains every block; no candidate is removed here.
                atomic_write_json(tracker.path, report)
                if settings.records_dir is not None:
                    atomic_write_json(settings.records_dir / "selection.json", report)

            publish_selection()
            execute = _selection_executor(
                session.execute, tracker, selection.control_panel, publish_selection
            )
        training_block = H20TrainingBlock(
            script=Path(__file__).resolve().parents[2] / "runtime/train.sh",
            root=config.output_dir / "sft", python=Path(config.runtime.sft_python),
            stop_inference=pool.stop, gpus=",".join(map(str, config.runtime.gpus)),
            max_length=config.sft_max_length, learning_rate=config.runtime.sft_learning_rate,
            master_port=config.runtime.sft_master_port,
            parameter_storage_dtype=config.runtime.sft_parameter_storage_dtype,
            causal_conv_backend=config.runtime.sft_causal_conv_backend, seed=settings.sft_seed,
        )
        outer_parent = str(config.model)
        latest_checkpoint = str(config.model)
        retention_history = []

        def retain_payloads():
            latest_state = training_block._training_state
            if latest_state is None:
                return
            protected_models = [outer_parent, latest_checkpoint]
            if tracker is not None:
                protected_models.append(tracker.selected_model_id)
            removed = prune_sft_payloads(
                training_block.root, latest_state=latest_state,
                protected_models=protected_models,
            )
            retention_history.extend(removed)
            report = {"latest_training_state": str(latest_state),
                      "protected_model_ids": list(dict.fromkeys(protected_models)),
                      "retired_payloads": retention_history}
            atomic_write_json(config.output_dir / "retention.json", report)
            if settings.records_dir is not None:
                atomic_write_json(settings.records_dir / "retention.json", report)

        def train_retained(model_id, examples, completed_epoch, target_epoch):
            nonlocal outer_parent, latest_checkpoint
            if completed_epoch == 0:
                outer_parent = model_id
            latest_checkpoint = training_block(model_id, examples, completed_epoch, target_epoch)
            retain_payloads()
            return latest_checkpoint

        def execute_retained(*args):
            batch = execute(*args)
            if tracker is not None:
                # The compatibility tracker may move protection during Valid.
                retain_payloads()
            return batch

        adapter = AutomationBenchAdapter(
            selection.discovery_batches, selection.control_panel, selection.test_panel,
            execute_retained, session.execute_acquisition, convert_sft, session.memory.carry,
        )
        trainer = SequentialModelTrainer(train_retained)

        def on_outer(execution):
            nonlocal outer_parent
            summary = {**outer_summary(execution), "elapsed_seconds": time.monotonic() - started}
            with (config.output_dir / "progress.jsonl").open("a") as stream:
                stream.write(json.dumps(summary) + "\n")
            print(json.dumps({"event": "automationbench_outer_complete", **summary}), flush=True)
            if settings.records_dir is not None:
                atomic_write_json(settings.records_dir / f"outer-{summary['outer']:02d}.json", summary)
            if tracker is None and execution.result.outcome == "STUDENT_ACCEPTED":
                outer_parent = execution.result.promoted_model_id
                retain_payloads()

        kwargs = dict(adapter=adapter, trainer=trainer, reuse_teacher_baseline=False,
                      acquisition_strategy=partial(
                          acquire_paired_advantage,
                          student_reward_ceiling=1.0,
                          minimum_teacher_reward=settings.awt_min_teacher_score,
                          teacher_max_attempts=settings.awt_teacher_max_attempts,
                      ),
                      acceptance_evaluator=paired_task_score_acceptance)
        state = initial_state(base_model_id=str(config.model), campaign_max_outers=settings.max_outers)
        if tracker is not None:
            rows = []
            stop = None
            for execution in run_campaign(state, **kwargs):
                on_outer(execution)
                rows.append(execution.result.model_dump(mode="json"))
                if isinstance(execution.next_state, CampaignStop):
                    stop = execution.next_state
            if stop is None:
                raise RuntimeError("AutomationBench campaign ended without a stop result")
            tracker.finish(stop.final_model_id)
            publish_selection()
            terminal = final_test(adapter, model_id=tracker.selected_model_id) if settings.terminal_test else None
            result = {"status": "complete", "stop": stop.model_dump(mode="json"),
                      "outer_results": rows, "final_test": rollout_summary(terminal),
                      "selection": json.loads(tracker.path.read_text())}
        elif settings.terminal_test:
            campaign = execute_campaign(state, on_outer=on_outer, **kwargs)
            result = {"status": "complete", "stop": campaign.stop.model_dump(mode="json"),
                      "outer_results": [row.model_dump(mode="json") for row in campaign.outer_results],
                      "final_test": rollout_summary(campaign.final_test)}
        else:
            # A diagnostic consumes the stock outer loop while leaving Test sealed.
            rows = []
            for execution in run_campaign(state, **kwargs):
                on_outer(execution)
                rows.append(execution.result.model_dump(mode="json"))
            result = {"status": "complete", "outer_results": rows, "final_test": None,
                      "terminal_test": "not requested for this diagnostic"}
        result["elapsed_seconds"] = time.monotonic() - started
        atomic_write_json(config.output_dir / "result.json", result)
        if settings.records_dir is not None:
            atomic_write_json(settings.records_dir / "result.json", result)
        return result
    except Exception as error:
        failure = {
            "error_type": type(error).__name__, "message": str(error),
            "elapsed_seconds": time.monotonic() - started,
        }
        atomic_write_json(config.output_dir / "failure.json", failure)
        if settings.records_dir is not None:
            atomic_write_json(settings.records_dir / "failure.json", failure)
        raise
    finally:
        if session is not None:
            session.close()
        pool.stop()
