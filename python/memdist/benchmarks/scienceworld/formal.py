"""Shared ScienceWorld settings for the CLI and legacy run_formal.py."""

from __future__ import annotations

import os
from pathlib import Path

from memdist.config import SCIENCEWORLD_FLOOR, RunConfig

TRAINING_SEED = 42
EVALUATION_SEED = 42
MEMORY_PRESENTATION = "evidence_full"
HISTORY_MODE = "full"

FORMAL_ENV = {
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "MEMDIST_SFT_EMPTY_CACHE_AFTER_DECISION": "1",
    "MEMDIST_SFT_FSDP_BACKWARD_PREFETCH": "backward_post",
    "SCIENCEWORLD_SFT_SUPERVISION": "drop_current_thought",
    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM": "0",
    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT": "0",
}


def formal_summary(config: RunConfig) -> dict[str, object]:
    from memdist.benchmarks.scienceworld.experiment import ScienceWorldExperimentBuilder

    builder = ScienceWorldExperimentBuilder(
        config.runtime.episode_batch_size,
        memory=config.memory,
        action_max_output_tokens=config.runtime.action_max_output_tokens,
        training_seed=TRAINING_SEED,
        evaluation_seed=EVALUATION_SEED,
    )
    return {
        "selection_plan": str(config.data_root / "selection.json"),
        "seeds": {"training": TRAINING_SEED, "sft": TRAINING_SEED, "evaluation": EVALUATION_SEED},
        "memory_presentation": MEMORY_PRESENTATION,
        "memory_settings": builder.resolved_memory_settings,
        "history_mode": HISTORY_MODE,
        "awt_min_teacher_native_score": SCIENCEWORLD_FLOOR,
        "scienceworld_runtime_options": dict(FORMAL_ENV),
    }


def configure_environment(
    *,
    extra_pythonpath: tuple[Path, ...] = (),
    java_home: Path | None = None,
) -> None:
    package_dir = Path(__file__).resolve().parents[3]
    # Never put all rollout packages ahead of SFT dependencies.
    paths = [str(package_dir)] if package_dir.name == "python" else []
    paths.extend(str(p.expanduser().resolve()) for p in extra_pythonpath)
    paths.extend(filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep)))
    if paths:
        os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
    if java_home is None and os.environ.get("JAVA_HOME"):
        java_home = Path(os.environ["JAVA_HOME"])
    if java_home is not None:
        home = java_home.expanduser().resolve()
        os.environ["JAVA_HOME"] = str(home)
        os.environ["PATH"] = str(home / "bin") + os.pathsep + os.environ.get("PATH", "")
    # A HotSpot perfdata warning on stdout can obscure the Py4J gateway port.
    options = os.environ.get("JAVA_TOOL_OPTIONS", "")
    if not {"-XX:-UsePerfData", "-XX:+UsePerfData"}.intersection(options.split()):
        os.environ["JAVA_TOOL_OPTIONS"] = (options + " -XX:-UsePerfData").strip()
    os.environ.update(FORMAL_ENV)


def formal_arguments(
    config: RunConfig,
    runtime_config: Path,
    *,
    run_root: Path,
    seed: int = TRAINING_SEED,
    jar: Path | None = None,
    run: bool = True,
) -> list[str]:
    args = [
        "--runtime-config",
        str(runtime_config),
        "--selection-plan",
        str(config.data_root / "selection.json"),
        "--run-root",
        str(run_root),
        "--training-seed",
        str(seed),
        "--evaluation-seed",
        str(EVALUATION_SEED),
        "--sft-seed",
        str(seed),
        "--final-model-selection",
        config.final_model_selection,
        "--memory-presentation",
        MEMORY_PRESENTATION,
        "--apply-memory-config",
        "--history-mode",
        HISTORY_MODE,
        "--awt-min-teacher-native-score",
        str(SCIENCEWORLD_FLOOR),
    ]
    if jar is not None:
        args += ["--scienceworld-jar", str(jar.expanduser().resolve())]
    if run:
        args.append("--run")
    return args
