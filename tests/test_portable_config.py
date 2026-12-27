from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from memdist.cli import campaign_arguments, prepare_benchmark
from memdist.config import load_config

ALF = Path("configs/alfworld/qwen35-9b.yaml")
SHOP = Path("configs/webshop/qwen35-9b.yaml")


def write_variant(config_file, profile, **overrides):
    settings = yaml.safe_load(profile.read_text())
    settings.update(overrides)
    config_file.write_text(yaml.safe_dump(settings))


def test_alfworld_prepares_bundled_template(tmp_path, monkeypatch):
    from memrl.tasks import alfworld

    config = load_config(ALF)
    monkeypatch.setenv("ALFWORLD_DATA", str(config.data_root))

    def backend(path):
        template = yaml.safe_load(path.read_text())
        assert template["dataset"]["data_path"].endswith("/train")
        cases = [
            SimpleNamespace(case_id=str(i), task_family="pick_and_place_simple", split=split)
            for i, split in enumerate(["train"] * 512 + ["valid_seen", "valid_unseen"])
        ]
        return SimpleNamespace(list_cases=lambda: cases)

    monkeypatch.setattr(alfworld, "OfficialALFWorldBackend", backend)
    paths = prepare_benchmark(config, tmp_path)
    assert paths["alfworld_config"].is_file()
    assert paths["alfworld_manifest"].is_file()


def test_webshop_prepares_bundled_split(tmp_path):
    paths = prepare_benchmark(load_config(SHOP), tmp_path)
    assert paths["webshop_split"].is_file()


def test_alfworld_recipe_uses_paired_awt_by_default():
    config = load_config(ALF)
    summary = config.method_summary()
    assert summary["memory"]["max_count"] == 5
    assert summary["acquisition"]["strategy"] == "paired_advantage_weighted_teacher"
    assert summary["acquisition"]["criterion"] == "strict_teacher_reward_gt_student_reward"
    assert summary["sft"]["loss"] == "unweighted_assistant_only_nll"
    assert config.model.is_absolute()


def test_explicit_legacy_target2_remains_reproducible(tmp_path):
    config_file = tmp_path / "alfworld-target2.yaml"
    write_variant(config_file, ALF, sft_acquisition="target2")

    config = load_config(config_file)

    assert config.resolved_sft_acquisition == "target2"
    assert config.method_summary()["acquisition"]["strategy"] == "target2"


def test_webshop_uses_score_only_for_acceptance():
    summary = load_config(SHOP).method_summary()
    assert summary["acceptance"] == "paired_mean_task_score"
    assert summary["acceptance_headroom"] == {
        "teacher": "(1-base_mean_task_score)/20",
        "student": "(1-base_mean_task_score)/20",
        "fraction": 0.05,
        "metric": "paired_mean_task_score",
        "binary_success": "paired diagnostic only",
        "rounding": "none; compare unrounded math.fsum values",
    }
    assert summary["memory"]["min_similarity"] is None
    assert summary["sft"]["loss"] == "unweighted_assistant_only_nll"


def test_webshop_awt_quality_floor_reaches_campaign_arguments(tmp_path):
    config_file = tmp_path / "webshop-awt-quality-floor.yaml"
    write_variant(config_file, SHOP, webshop_awt_min_teacher_score=1.0)
    config = load_config(config_file)
    paths = prepare_benchmark(config, tmp_path / "prepared-quality-floor")
    args = campaign_arguments(config, paths)

    assert args.webshop_awt_min_teacher_score == 1.0
    assert config.method_summary()["acquisition"]["minimum_teacher_reward"] == 1.0


def test_webshop_awt_quality_floor_rejects_non_awt_config(tmp_path):
    config_file = tmp_path / "webshop-target2-quality-floor.yaml"
    write_variant(config_file, SHOP, sft_acquisition="target2", webshop_awt_min_teacher_score=1.0)

    with pytest.raises(ValueError, match="requires sft_acquisition: awt"):
        load_config(config_file)


def test_webshop_uses_baseline_valid_selection_and_independent_test(tmp_path):
    path = tmp_path / "valid.yaml"
    write_variant(path, SHOP, webshop_development_source="valid")
    config = load_config(path)
    paths = prepare_benchmark(config, tmp_path)
    args = campaign_arguments(config, paths)

    assert args.webshop_development_source == "valid"
    assert args.webshop_max_steps == 15


def test_webshop_legacy_index_selection_is_explicit(tmp_path):
    config_file = tmp_path / "webshop-legacy.yaml"
    write_variant(config_file, SHOP, webshop_development_source="legacy_index_test109")
    config = load_config(config_file)
    paths = prepare_benchmark(config, tmp_path / "prepared")
    args = campaign_arguments(config, paths)

    assert args.webshop_development_source == "legacy_index_test109"


def test_webshop_native_thinking_prompt_contract_reaches_campaign_arguments(tmp_path):
    config_file = tmp_path / "webshop-thinking.yaml"
    write_variant(config_file, SHOP, webshop_prompt_contract="concise_native_thinking_action_v1")
    config = load_config(config_file)
    paths = prepare_benchmark(config, tmp_path / "prepared-thinking")
    args = campaign_arguments(config, paths)

    assert args.webshop_prompt_contract == "concise_native_thinking_action_v1"


def test_webshop_seed_xml_action_contract_reaches_campaign_arguments(tmp_path):
    config_file = tmp_path / "webshop-seed-xml-action.yaml"
    write_variant(config_file, SHOP, webshop_prompt_contract="seed_xml_action_v1")
    config = load_config(config_file)
    paths = prepare_benchmark(config, tmp_path / "prepared-seed-xml-action")
    args = campaign_arguments(config, paths)

    assert args.webshop_prompt_contract == "seed_xml_action_v1"


def test_config_is_not_relative_to_installed_package(tmp_path, monkeypatch):
    config_file = ALF.resolve()
    monkeypatch.chdir(tmp_path)
    config = load_config(config_file)
    assert config.model == tmp_path / "models/Qwen3.5-9B"


def test_unknown_option_is_not_silently_ignored(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(ALF.read_text() + "memroy: {}\n")
    with pytest.raises(ValueError, match="memroy"):
        load_config(config_file)
