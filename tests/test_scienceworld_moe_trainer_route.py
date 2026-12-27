import json
from types import SimpleNamespace

import pytest

from memdist.benchmarks.scienceworld.train_entry import replace_trainer_entry
from memdist.benchmarks.scienceworld.trainer_entry import _trainer_module
from memdist.benchmarks.scienceworld import trainer_entry


def test_full_thought_supervision_keeps_production_tokenizer(monkeypatch):
    monkeypatch.setenv("SCIENCEWORLD_SFT_SUPERVISION", "thought_action")
    production = object()
    probe = SimpleNamespace(_tokenize_trajectory=production)
    monkeypatch.setattr(trainer_entry, "_load_labels", lambda: pytest.fail("Action-only adapter loaded"))
    assert trainer_entry._configure_supervision(probe) == "thought_action"
    assert probe._tokenize_trajectory is production


def test_default_supervision_keeps_drop_current_thought(monkeypatch):
    monkeypatch.delenv("SCIENCEWORLD_SFT_SUPERVISION", raising=False)
    production = object()
    probe = SimpleNamespace(_tokenize_trajectory=production)
    captured = {}

    def tokenize(*args, **kwargs):
        captured.update(kwargs)
        return {"labels": [7, 8]}

    monkeypatch.setattr(trainer_entry, "_load_labels", lambda: SimpleNamespace(tokenize_trajectory_thought_conditioning=tokenize))
    assert trainer_entry._configure_supervision(probe) == "drop_current_thought"
    assert probe._tokenize_trajectory(None, None, 16384) == {"labels": [7, 8]}
    assert captured["arm"] == "drop_thought"
    assert captured["base_tokenize"] is production


def test_unknown_supervision_does_not_silently_change_labels(monkeypatch):
    monkeypatch.setenv("SCIENCEWORLD_SFT_SUPERVISION", "keep_thought")
    with pytest.raises(ValueError, match="SCIENCEWORLD_SFT_SUPERVISION"):
        trainer_entry._configure_supervision(SimpleNamespace())


def test_private_entry_preserves_moe_resume_route_for_official_and_exported_models(tmp_path):
    for model_type in ("qwen3_5_moe", "qwen3_5_moe_text"):
        model = tmp_path / model_type
        model.mkdir()
        (model / "config.json").write_text(json.dumps({"model_type": model_type}))
        argv = ["--model-path", str(model)]
        assert _trainer_module(argv) == "memdist.sft.trainer"
        assert _trainer_module([*argv, "--resume-training-state", "state"]) == "memdist.sft.qwen35_moe_dcp_resume"
        command = ["python", "-m", "memdist.sft.qwen35_moe_dcp_resume", *argv]
        assert replace_trainer_entry(command, tmp_path / "trainer_entry.py") == [
            "python", str(tmp_path / "trainer_entry.py"), *argv
        ]


def test_private_entry_keeps_dense_resume_on_standard_trainer(tmp_path):
    model = tmp_path / "dense"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "qwen3_5_text"}))
    assert _trainer_module([
        "--model-path", str(model), "--resume-training-state", "state"
    ]) == "memdist.sft.trainer"
