"""Portable, user-facing machine configuration for the current MemDist method."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from string import Template
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from memdist.runtime.automationbench import service_options, sft_options


SCIENCEWORLD_FLOOR = 75


class MemoryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_count: int = Field(default=5, ge=1, le=5)
    min_similarity: float | None = Field(default=0.9, ge=-1, le=1)
    score_margin: float = Field(default=1.0, ge=0)
    min_selected_count: int = Field(default=0, ge=0)


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpus: list[int] = Field(default_factory=lambda: list(range(8)), min_length=1)
    policy_tensor_parallel_size: int = Field(default=1, ge=1)
    python: str = sys.executable
    sft_python: str = sys.executable
    policy_base_port: int = Field(default=18035, ge=1024, le=65527)
    nccl_base_port: int = Field(default=18135, ge=1024, le=65535)
    embedding_port: int = Field(default=18031, ge=1024, le=65535)
    policy_memory_fraction: float = Field(default=0.70, gt=0, lt=1)
    embedding_memory_fraction: float = Field(default=0.10, gt=0, lt=1)
    policy_deterministic_inference: bool = False
    policy_sampling_backend: Literal["pytorch"] | None = None
    policy_random_seed: int | None = Field(default=None, ge=0)
    policy_disable_radix_cache: bool = False
    policy_max_running_requests: int | None = Field(default=None, ge=1)
    replica_capacity: int = Field(default=8, ge=1)
    episode_batch_size: int = Field(default=64, ge=1)
    startup_timeout_seconds: int = Field(default=900, ge=1)
    sft_master_port: int = Field(default=29823, ge=1024, le=65535)
    sft_learning_rate: float = Field(default=4e-6, gt=0, allow_inf_nan=False)
    sft_parameter_storage_dtype: Literal["bf16", "fp32"] = "bf16"
    sft_causal_conv_backend: Literal["auto", "torch"] = "auto"
    thinking_enabled: bool = False
    reflection_thinking_enabled: bool = False
    action_max_output_tokens: int = Field(default=512, ge=1)

    @model_validator(mode="after")
    def check_layout(self) -> RuntimeConfig:
        if self.policy_deterministic_inference:
            if self.policy_sampling_backend != "pytorch":
                raise ValueError(
                    "deterministic policy inference requires policy_sampling_backend: pytorch"
                )
            if self.policy_random_seed is None:
                raise ValueError(
                    "deterministic policy inference requires policy_random_seed"
                )
        elif self.policy_sampling_backend is not None:
            raise ValueError(
                "policy_sampling_backend requires policy_deterministic_inference: true"
            )
        if len(set(self.gpus)) != len(self.gpus) or any(gpu < 0 for gpu in self.gpus):
            raise ValueError("gpus must contain unique non-negative physical GPU indices")
        if len(self.gpus) % self.policy_tensor_parallel_size != 0:
            raise ValueError("gpus must divide evenly into policy tensor-parallel groups")
        if self.episode_batch_size > self.policy_replica_count * self.replica_capacity:
            raise ValueError("episode_batch_size exceeds GPU replicas x replica_capacity")
        if self.embedding_port in range(
            self.policy_base_port, self.policy_base_port + self.policy_replica_count
        ):
            raise ValueError("embedding and policy ports overlap")
        if self.policy_base_port + self.policy_replica_count > 65536:
            raise ValueError("policy ports exceed 65535")
        nccl_ports = set(
            range(self.nccl_base_port, self.nccl_base_port + self.policy_replica_count + 1)
        )
        if max(nccl_ports) > 65535:
            raise ValueError("NCCL ports exceed 65535")
        service_ports = set(
            range(self.policy_base_port, self.policy_base_port + self.policy_replica_count)
        ) | {self.embedding_port}
        if nccl_ports & service_ports:
            raise ValueError("NCCL and HTTP service ports overlap")
        if self.policy_memory_fraction + self.embedding_memory_fraction >= 1:
            raise ValueError(
                "policy and embedding share the last GPU; their fractions must sum below 1"
            )
        return self

    @property
    def policy_replica_count(self) -> int:
        return len(self.gpus) // self.policy_tensor_parallel_size

    @property
    def policy_gpu_groups(self) -> tuple[tuple[int, ...], ...]:
        size = self.policy_tensor_parallel_size
        return tuple(
            tuple(self.gpus[index : index + size]) for index in range(0, len(self.gpus), size)
        )


class AlfworldConfig(BaseModel):
    """Measured ALFWorld adapter choices, independent of model size."""

    model_config = ConfigDict(extra="forbid")

    teacher_headroom_denominator: int = Field(default=20, ge=1)
    student_headroom_denominator: int = Field(default=20, ge=1)
    memory_injection_deduplicate: bool = False
    awt_teacher_stop_policy: Literal["usable_positive", "first_success"] = (
        "usable_positive"
    )


class AutomationBenchConfig(BaseModel):
    """Native AutomationBench execution and data selection settings."""

    model_config = ConfigDict(extra="forbid")

    split_manifest: Path
    worker_command: list[str] = Field(min_length=1)
    chat_template: Path
    paper_runtime: Literal["9b", "27b", "35b-a3b"] | None = None
    records_dir: Path | None = None
    recovery_from: Path | None = None
    train_per_outer: int = Field(default=128, ge=1, le=600)
    max_outers: int = Field(default=10, ge=1, le=10)
    control_size: int | None = Field(default=None, ge=1, le=100)
    seed: int = Field(default=42, ge=0)
    evaluation_seeds: tuple[int, int, int] = (1001, 1002, 1003)
    sft_seed: int = Field(default=42, ge=0)
    awt_min_teacher_score: float | None = Field(
        default=None, ge=0, le=1, allow_inf_nan=False
    )
    # Legacy runs omitted this field and used the core default of ten.
    awt_teacher_max_attempts: int = Field(default=10, ge=1, le=10)
    sft_strip_tool_call_thought: bool = False
    context_management: Literal["none", "api_search_compact", "api_search_dedup"] = "none"
    temperature: float = Field(default=0.8, ge=0, le=2, allow_inf_nan=False)
    validation_temperature: float = Field(default=0.4, ge=0, le=2, allow_inf_nan=False)
    max_steps: int = Field(default=50, ge=1)
    # Omitted in legacy runs, which allowed three consecutive no-tool turns.
    # New formal profiles explicitly select first-no-tool termination with 1.
    no_tool_turn_limit: Literal[1, 3] = 3
    max_output_tokens: int = Field(default=4096, ge=1)
    context_length: int = Field(default=65536, ge=1)
    timeout_seconds: int = Field(default=1200, ge=1)
    terminal_test: bool = True

    def resolved_runtime_options(self) -> dict[str, dict[str, str]]:
        return {
            "sft": sft_options(self.paper_runtime, os.environ),
            "services": service_options(self.paper_runtime, os.environ),
        }

    @model_validator(mode="after")
    def check_evaluation_seeds(self) -> AutomationBenchConfig:
        if len(set(self.evaluation_seeds)) != 3 or min(self.evaluation_seeds) < 0:
            raise ValueError("AutomationBench requires three distinct non-negative evaluation seeds")
        return self


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    benchmark: Literal["alfworld", "webshop", "scienceworld", "automationbench"]
    model: Path
    embedding_model: Path
    data_root: Path
    output_dir: Path
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    sft_max_length: int = Field(default=4096, ge=1)
    sft_acquisition: Literal["awt", "target2", "pass1", "first_success"] | None = None
    final_model_selection: Literal["last_accepted", "valid_peak"] = "last_accepted"
    webshop_development_source: Literal[
        "valid", "train_product_disjoint", "legacy_index_test109"
    ] = "valid"
    webshop_awt_min_teacher_score: float | None = Field(
        default=None, ge=0.0, le=1.0, allow_inf_nan=False
    )
    webshop_memory_view: Literal["stored", "facts_v1", "success_only_v1"] = "stored"
    webshop_prompt_contract: Literal[
        "plain_thought_action_v1",
        "concise_native_thinking_action_v1",
        "seed_xml_action_v1",
        "seed_xml_think_action_v1",
    ] = "plain_thought_action_v1"
    alfworld: AlfworldConfig | None = None
    automationbench: AutomationBenchConfig | None = None

    @property
    def policy_model_id(self) -> str:
        """Stable served alias derived from the configured base-model directory."""
        return self.model.name

    @model_validator(mode="after")
    def check_method(self) -> RunConfig:
        if self.benchmark == "automationbench":
            if self.automationbench is None:
                raise ValueError("AutomationBench requires explicit native worker and split settings")
        elif self.automationbench is not None:
            raise ValueError("automationbench settings apply only to AutomationBench")
        if self.benchmark == "alfworld":
            if self.alfworld is None:
                self.alfworld = AlfworldConfig()
            if self.memory.max_count != 5 or self.memory.min_selected_count != 0:
                raise ValueError("the ALFWorld recipe uses dynamic 0-5 memories")
            if self.memory.min_similarity is None:
                raise ValueError("ALFWorld requires memory.min_similarity")
        elif self.benchmark == "webshop" and self.memory.min_selected_count != 1:
            raise ValueError("the current WebShop recipe uses min_selected_count=1")
        if self.memory.min_selected_count > self.memory.max_count:
            raise ValueError("memory.min_selected_count cannot exceed max_count")
        if self.benchmark != "alfworld" and self.alfworld is not None:
            raise ValueError("alfworld settings apply only to benchmark: alfworld")
        if self.benchmark != "webshop" and self.webshop_memory_view != "stored":
            raise ValueError("webshop_memory_view applies only to benchmark: webshop")
        if self.sft_acquisition is None:
            self.sft_acquisition = "awt"
        if self.sft_acquisition == "first_success" and self.benchmark not in {"alfworld", "webshop"}:
            raise ValueError("first_success is available only for ALFWorld and WebShop")
        if self.benchmark != "webshop" and self.webshop_development_source != "valid":
            raise ValueError("webshop_development_source applies only to benchmark: webshop")
        if self.benchmark != "webshop" and self.webshop_awt_min_teacher_score is not None:
            raise ValueError("webshop_awt_min_teacher_score applies only to benchmark: webshop")
        if self.sft_acquisition != "awt" and self.webshop_awt_min_teacher_score is not None:
            raise ValueError("webshop_awt_min_teacher_score requires sft_acquisition: awt")
        if (
            self.benchmark != "webshop"
            and self.webshop_prompt_contract != "plain_thought_action_v1"
        ):
            raise ValueError("webshop_prompt_contract applies only to benchmark: webshop")
        return self

    @property
    def runtime_dir(self) -> Path:
        return self.output_dir.with_name(self.output_dir.name + "-runtime")

    @property
    def resolved_sft_acquisition(self) -> str:
        if self.sft_acquisition is None:
            raise ValueError("SFT acquisition was not resolved during config validation")
        return self.sft_acquisition

    def method_summary(self) -> dict[str, object]:
        strategy = self.resolved_sft_acquisition
        if strategy == "awt":
            acquisition: dict[str, object] = {
                "strategy": "paired_advantage_weighted_teacher",
                "student_attempts_per_case": 1,
                "student_memory": "none",
                "teacher_memory": "read_only",
                "teacher_max_attempts_per_case": 10,
                "teacher_stop_policy": (
                    self.alfworld.awt_teacher_stop_policy
                    if self.benchmark == "alfworld" and self.alfworld is not None
                    else "usable_positive"
                ),
                "criterion": "strict_teacher_reward_gt_student_reward",
                "weights": {"positive": 1, "tie": 0, "negative": 0},
                **(
                    {"minimum_teacher_reward": self.webshop_awt_min_teacher_score}
                    if self.benchmark == "webshop"
                    else {}
                ),
            }
            acquisition["student_reward_ceiling"] = 1.0
            if self.benchmark == "scienceworld":
                acquisition["minimum_teacher_reward"] = SCIENCEWORLD_FLOOR / 100
            if self.benchmark == "automationbench" and self.automationbench is not None:
                acquisition["minimum_teacher_reward"] = self.automationbench.awt_min_teacher_score
                acquisition["teacher_max_attempts_per_case"] = self.automationbench.awt_teacher_max_attempts
        elif strategy == "first_success":
            acquisition = {
                "strategy": "first_success",
                "success_only": True,
                "teacher_max_attempts_per_case": 10,
                "max_trajectories_per_case": 1,
                "require_memory": True,
                "compare_parent": False,
            }
        elif strategy == "pass1":
            acquisition = {"strategy": "pass1", "attempts_per_case": 1}
        else:
            acquisition = {
                "strategy": "target2",
                "success_only": True,
                "max_attempts": 10,
                "coverage_milestone": 5,
                "target_diverse_successes": 2,
                "min_action_distance": 0.1,
                "early_stop_per_case": True,
            }
        summary: dict[str, object] = {
            "benchmark": self.benchmark,
            "method": (
                "dynamic_memory_paired_awt_sft"
                if strategy == "awt"
                else "dynamic_memory_passk_sft"
            ),
            "model": str(self.model),
            "embedding_model": str(self.embedding_model),
            "data_root": str(self.data_root),
            "output_dir": str(self.output_dir),
            "memory": self.memory.model_dump(),
            "acquisition": acquisition,
            "sft": {"loss": "unweighted_assistant_only_nll", "max_length": self.sft_max_length},
            "acceptance": (
                "paired_binary_success_headroom"
                if self.benchmark == "alfworld"
                else "paired_mean_task_score"
            ),
            "outers": 10,
            "discovery_epochs_per_outer": 8,
            "teacher_looks": [5, 6, 7, 8],
            "teacher_baseline": "fresh_per_outer_reused_within_outer",
            "student_epoch_looks": [5, 7, 9, 11],
            "validation": {
                "seed_runs": 3,
                "aggregation": "mean",
                "applies_to": ["teacher", "student", "test"],
            },
            "evaluation_memory": "none",
            "final_model_selection": self.final_model_selection,
            "runtime": self.runtime.model_dump(),
        }
        if self.benchmark == "scienceworld":
            from memdist.benchmarks.scienceworld.formal import formal_summary

            summary.update(formal_summary(self))
        if self.benchmark == "webshop":
            summary["webshop_memory_view"] = self.webshop_memory_view
            summary["webshop_prompt_contract"] = self.webshop_prompt_contract
            summary["acceptance_headroom"] = {
                "teacher": "(1-base_mean_task_score)/20",
                "student": "(1-base_mean_task_score)/20",
                "fraction": 0.05,
                "metric": "paired_mean_task_score",
                "binary_success": "paired diagnostic only",
                "rounding": "none; compare unrounded math.fsum values",
            }
        if self.alfworld is not None:
            summary["alfworld"] = self.alfworld.model_dump()
            summary["acceptance_headroom"] = {
                "teacher": f"ceil(base_failures/{self.alfworld.teacher_headroom_denominator})",
                "student": f"ceil(base_failures/{self.alfworld.student_headroom_denominator})",
                "metric": "paired_binary_success_headroom",
                "aggregation": "case_by_seed_total",
            }
        if self.automationbench is not None:
            summary["automationbench"] = self.automationbench.model_dump(mode="json")
            summary["automationbench_runtime_options"] = (
                self.automationbench.resolved_runtime_options()
            )
            summary["outers"] = self.automationbench.max_outers
            summary["acceptance_headroom"] = {
                "metric": "native_partial_credit",
                "teacher": "(1-base_mean_task_score)/20",
                "student": "(1-base_mean_task_score)/20",
            }
            summary["recipe_status"] = "experimental_native_integration"
        return summary


def asset_root() -> Path:
    """Use the checkout alongside this module, never an unrelated current directory."""
    package = Path(__file__).resolve().parent
    checkout = package.parents[1]
    if package.parent.name == "python" and (checkout / "configs").is_dir():
        return checkout
    # A user or --target installation may live outside sys.prefix.
    for base in (package.parent, Path(sys.prefix), *package.parents[3:4]):
        root = base / "share/memdist"
        if (root / "configs").is_dir():
            return root
    raise FileNotFoundError("MemDist recipes are missing. Install the complete distribution.")


def _resolve_bundled_assets(path: Path, document: dict[str, Any]) -> None:
    """Resolve manifests alongside a shipped recipe. Model/data paths remain user-local."""
    if document.get("benchmark") == "scienceworld":
        if document.get("data_root") == "./configs/scienceworld":
            folder = path.parent
            if not (folder / "selection.json").is_file():
                folder = asset_root() / "configs/scienceworld"
            document["data_root"] = folder
        return
    options = document.get("automationbench")
    if not isinstance(options, dict) or not options.get("paper_runtime"):
        return
    if options.get("split_manifest") == "configs/automationbench/task_split_seed42.json":
        manifest = path.parent / "task_split_seed42.json"
        if not manifest.is_file():
            manifest = asset_root() / "configs/automationbench/task_split_seed42.json"
        options["split_manifest"] = manifest
    if document.get("model") != "${AUTOMATIONBENCH_MODEL_VIEW}":
        return
    size = str(options["paper_runtime"]).upper()
    source = os.environ.get("AUTOMATIONBENCH_SOURCE", "./datasets/AutomationBench")
    model = os.environ.get("AUTOMATIONBENCH_MODEL_VIEW", f"./models/automation/Qwen3.5-{size}")
    defaults = {
        "AUTOMATIONBENCH_MODEL_VIEW": model,
        "MEMDIST_EMBEDDING_MODEL": "./models/Qwen3-0.6B-Embedding",
        "AUTOMATIONBENCH_SOURCE": source,
        "AUTOMATIONBENCH_RUN_ROOT": f"./runs/automationbench-{size.lower()}",
        "AUTOMATIONBENCH_PYTHON": str(Path(source).expanduser().absolute() / ".venv/bin/python"),
        "MEMDIST_ROOT": str(asset_root()),
        "MEMDIST_PYTHON": sys.executable,
        "MEMDIST_SFT_PYTHON": sys.executable,
    }

    values = {k: os.environ.get(k, default) for k, default in defaults.items()}

    def expand(value: str) -> str:
        return Template(value).safe_substitute(values)

    for key in ("model", "embedding_model", "data_root", "output_dir"):
        document[key] = expand(document[key])
    for key in ("python", "sft_python"):
        document["runtime"][key] = expand(document["runtime"][key])
    options["chat_template"] = expand(options["chat_template"])
    options["worker_command"] = [expand(arg) for arg in options["worker_command"]]


def load_config(path: Path) -> RunConfig:
    """Resolve paths against the caller's working directory, not this checkout."""
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("the configuration must be a YAML mapping")
    document = dict(document)
    _resolve_bundled_assets(path.resolve(), document)
    if isinstance(document.get("runtime"), dict):
        document["runtime"] = dict(document["runtime"])
        for name in ("python", "sft_python"):
            value = document["runtime"].get(name)
            if value is not None and ("/" in str(value) or "$" in str(value)):
                # A virtualenv's ``bin/python`` is normally a symlink.  Keep that
                # path intact so Python discovers the intended pyvenv.cfg instead
                # of silently launching the base interpreter.
                expanded = Path(os.path.expandvars(str(value))).expanduser()
                document["runtime"][name] = os.path.abspath(expanded)
    for name in ("model", "embedding_model", "data_root", "output_dir"):
        if name in document:
            document[name] = Path(os.path.expandvars(str(document[name]))).expanduser().resolve()
    if document.get("benchmark") == "webshop":
        document["memory"] = {
            "max_count": 2,
            "min_similarity": None,
            "min_selected_count": 1,
            **document.get("memory", {}),
        }
    elif document.get("benchmark") == "automationbench":
        document.setdefault("sft_max_length", 65536)
        document["memory"] = {
            "max_count": 3,
            "min_similarity": None,
            "min_selected_count": 0,
            **document.get("memory", {}),
        }
    if isinstance(document.get("automationbench"), dict):
        document["automationbench"] = dict(document["automationbench"])
        for name in ("split_manifest", "chat_template", "records_dir", "recovery_from"):
            if document["automationbench"].get(name) is not None:
                value = document["automationbench"][name]
                document["automationbench"][name] = Path(os.path.expandvars(str(value))).expanduser().resolve()
        if "worker_command" in document["automationbench"]:
            document["automationbench"]["worker_command"] = [
                os.path.expandvars(str(value)) for value in document["automationbench"]["worker_command"]
            ]
    return RunConfig.model_validate(document)
