from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from memdist.config import load_config
from memdist.recipes import profile_path

REPOSITORY = Path(__file__).resolve().parents[1]
CONFIGS = REPOSITORY / "configs"


def _load(name: str):  # type: ignore[no-untyped-def]
    return load_config(CONFIGS / name)


def _raw(name: str) -> dict[str, object]:
    document = yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    return document


def _strings(value: object):  # type: ignore[no-untyped-def]
    if isinstance(value, dict):
        for child in value.values():
            yield from _strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _strings(child)
    elif isinstance(value, str):
        yield value


def test_paper_profiles_are_complete_and_portable() -> None:
    expected = {
        f"{benchmark}/qwen35-{size}.yaml"
        for benchmark in ("alfworld", "webshop", "scienceworld", "automationbench")
        for size in ("9b", "27b", "35b-a3b")
    }
    assert {p.relative_to(CONFIGS).as_posix() for p in CONFIGS.rglob("*.yaml")} == expected
    for name in sorted(expected):
        benchmark = Path(name).parent.name
        size = Path(name).stem.removeprefix("qwen35-")
        path = profile_path(benchmark, size)
        assert path.parts[-2:] == Path(name).parts
        assert path.read_bytes() == (CONFIGS / name).read_bytes()
        if size == "35b-a3b":
            assert profile_path(benchmark, "moe") == path
        document = _raw(name)
        config = _load(name)
        assert config.benchmark == benchmark
        assert not any(value.startswith("/") for value in _strings(document))
        assert document["sft_acquisition"] == "awt"
        assert document["final_model_selection"] == "last_accepted"
        assert config.final_model_selection == "last_accepted"
        if benchmark not in ("alfworld", "webshop"):
            continue
        assert document["sft_max_length"] == 4096
        runtime = document["runtime"]
        assert isinstance(runtime, dict)
        assert runtime["gpus"] == list(range(8))
        assert runtime["sft_learning_rate"] == 4e-6
        assert runtime["thinking_enabled"] is False
        assert runtime["reflection_thinking_enabled"] is False
        assert config.method_summary()["student_epoch_looks"] == [5, 7, 9, 11]
        assert config.method_summary()["acquisition"]["student_reward_ceiling"] == 1.0


def test_alfworld_qwen35_9b_profile() -> None:
    config = _load("alfworld/qwen35-9b.yaml")

    assert config.benchmark == "alfworld"
    assert config.model.name == "Qwen3.5-9B"
    assert config.resolved_sft_acquisition == "awt"
    assert config.alfworld is not None
    assert config.alfworld.teacher_headroom_denominator == 10
    assert config.alfworld.student_headroom_denominator == 20
    assert config.alfworld.memory_injection_deduplicate is False
    assert config.alfworld.awt_teacher_stop_policy == "first_success"
    assert config.memory.max_count == 5
    assert config.memory.min_similarity == 0.9
    assert config.memory.min_selected_count == 0
    assert config.runtime.policy_tensor_parallel_size == 1
    assert config.runtime.policy_replica_count == 8
    assert config.runtime.episode_batch_size == 64
    assert config.runtime.replica_capacity == 8
    assert config.runtime.sft_learning_rate == 4e-6
    assert config.runtime.sft_parameter_storage_dtype == "bf16"
    assert config.runtime.sft_causal_conv_backend == "torch"
    assert config.runtime.thinking_enabled is False
    assert config.runtime.reflection_thinking_enabled is False
    assert config.sft_max_length == 4096


@pytest.mark.parametrize(
    "name",
    [
        "alfworld/qwen35-9b.yaml",
        "alfworld/qwen35-27b.yaml",
        "alfworld/qwen35-35b-a3b.yaml",
    ],
)
def test_alfworld_paper_profiles_restore_first_teacher_success_stop(name: str) -> None:
    config = _load(name)
    assert config.alfworld is not None
    assert config.alfworld.awt_teacher_stop_policy == "first_success"
    assert config.method_summary()["acquisition"]["teacher_stop_policy"] == "first_success"


@pytest.mark.parametrize("name", ["alfworld/qwen35-9b.yaml", "webshop/qwen35-9b.yaml"])
def test_9b_reproduction_preserves_historical_parallel_runtime(name: str) -> None:
    runtime = _load(name).runtime

    assert runtime.policy_deterministic_inference is False
    assert runtime.policy_sampling_backend is None
    assert runtime.policy_random_seed is None
    assert runtime.policy_disable_radix_cache is False
    assert runtime.policy_max_running_requests is None
    assert runtime.policy_tensor_parallel_size == 1
    assert runtime.policy_replica_count == 8
    assert runtime.episode_batch_size == 64
    assert runtime.replica_capacity == 8


def test_webshop_qwen35_9b_profile() -> None:
    config = _load("webshop/qwen35-9b.yaml")

    assert config.benchmark == "webshop"
    assert config.model.name == "Qwen3.5-9B"
    assert config.resolved_sft_acquisition == "awt"
    assert config.webshop_development_source == "legacy_index_test109"
    assert config.webshop_awt_min_teacher_score == 1.0
    assert config.webshop_prompt_contract == "plain_thought_action_v1"
    assert config.webshop_memory_view == "success_only_v1"
    assert config.memory.max_count == 2
    assert config.memory.min_similarity is None
    assert config.memory.min_selected_count == 1
    assert config.runtime.policy_tensor_parallel_size == 1
    assert config.runtime.policy_replica_count == 8
    assert config.runtime.episode_batch_size == 64
    assert config.runtime.replica_capacity == 8
    assert config.runtime.sft_learning_rate == 4e-6
    assert config.runtime.sft_parameter_storage_dtype == "bf16"
    assert config.runtime.thinking_enabled is False
    assert config.runtime.reflection_thinking_enabled is False
    assert config.sft_max_length == 4096


def test_alfworld_qwen35_27b_profile() -> None:
    config = _load("alfworld/qwen35-27b.yaml")

    assert config.alfworld is not None
    assert config.alfworld.teacher_headroom_denominator == 20
    assert config.alfworld.student_headroom_denominator == 20
    assert config.alfworld.memory_injection_deduplicate is True
    assert config.runtime.policy_tensor_parallel_size == 4
    assert config.runtime.policy_replica_count == 2
    assert config.runtime.episode_batch_size == 32
    assert config.runtime.replica_capacity == 16
    assert config.runtime.sft_parameter_storage_dtype == "bf16"


def test_alfworld_qwen35_35b_a3b_profile() -> None:
    config = _load("alfworld/qwen35-35b-a3b.yaml")

    assert config.alfworld is not None
    assert config.alfworld.teacher_headroom_denominator == 10
    assert config.alfworld.student_headroom_denominator == 20
    assert config.alfworld.memory_injection_deduplicate is False
    assert config.runtime.policy_tensor_parallel_size == 2
    assert config.runtime.policy_replica_count == 4
    assert config.runtime.episode_batch_size == 32
    assert config.runtime.replica_capacity == 8
    assert config.runtime.sft_parameter_storage_dtype == "bf16"


def test_webshop_qwen35_27b_profile() -> None:
    config = _load("webshop/qwen35-27b.yaml")

    assert config.webshop_development_source == "legacy_index_test109"
    assert config.webshop_awt_min_teacher_score == 1.0
    assert config.webshop_memory_view == "stored"
    assert config.memory.max_count == 2
    assert config.runtime.policy_tensor_parallel_size == 4
    assert config.runtime.policy_replica_count == 2
    assert config.runtime.episode_batch_size == 32
    assert config.runtime.replica_capacity == 16
    assert config.runtime.sft_parameter_storage_dtype == "bf16"


def test_webshop_qwen35_35b_a3b_profile() -> None:
    config = _load("webshop/qwen35-35b-a3b.yaml")

    assert config.webshop_development_source == "legacy_index_test109"
    assert config.webshop_awt_min_teacher_score == 0.75
    assert config.webshop_memory_view == "stored"
    assert config.memory.max_count == 1
    assert config.runtime.policy_tensor_parallel_size == 2
    assert config.runtime.policy_replica_count == 4
    assert config.runtime.episode_batch_size == 32
    assert config.runtime.replica_capacity == 8
    assert config.runtime.sft_parameter_storage_dtype == "bf16"


@pytest.mark.parametrize("name", ["qwen35-9b.yaml", "qwen35-35b-a3b.yaml", "qwen35-27b.yaml"])
def test_scienceworld_paper_profiles_use_fp32(name: str) -> None:
    config = load_config(CONFIGS / "scienceworld" / name)
    assert config.runtime.sft_parameter_storage_dtype == "fp32"
    assert config.final_model_selection == "last_accepted"


def test_scienceworld_27b_paper_profile_uses_top_two_memory_entries() -> None:
    config = load_config(CONFIGS / "scienceworld" / "qwen35-27b.yaml")
    assert config.memory.max_count == 2
