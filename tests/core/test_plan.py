"""The plan contains algorithm parameters and nothing else."""

from __future__ import annotations

import pytest

from memdist.core.plan import AcquisitionConfig, DiscoveryConfig, MemDistConfig


def test_default_config_describes_dynamic_memory_success_only_target2() -> None:
    config = MemDistConfig()
    assert config.max_outers == 10
    assert config.discovery.epochs == 8
    assert config.discovery.selected_memories == 5
    assert config.teacher_look_epochs == (5, 6, 7, 8)
    assert config.teacher_headroom_denominator == 10
    assert config.student_check_epochs == (5, 7, 9, 11)
    assert config.student_headroom_denominator == 20
    assert config.acquisition.strategy == "target2"
    assert config.acquisition.success_only is True
    assert config.acquisition.initial_attempts == 5
    assert config.acquisition.max_attempts == 10
    assert config.acquisition.target_diverse_per_case == 2
    assert config.acquisition.min_diverse_distance == 0.1


def test_data_volumes_are_explicit_algorithm_inputs() -> None:
    config = MemDistConfig(
        discovery=DiscoveryConfig(cases_per_epoch=256, episode_batch_size=32),
        acquisition=AcquisitionConfig(cases=384),
    )
    assert config.discovery.cases_per_epoch == 256
    assert config.discovery.episode_batch_size == 32
    assert config.acquisition.cases == 384
    assert config.acquisition.success_only is True


def test_fixed_algorithm_schedule_cannot_drift_through_run_config() -> None:
    with pytest.raises(ValueError):
        MemDistConfig(max_outers=8)
    with pytest.raises(ValueError):
        DiscoveryConfig(epochs=6)


def test_config_contains_no_environment_or_artifact_identity() -> None:
    fields = set(MemDistConfig.model_fields)
    assert fields == {"max_outers", "discovery", "acquisition"}
