
import pytest

from memdist.benchmarks.automationbench.retention import prune_sft_payloads


def test_retention_keeps_parent_sr_best_latest_and_unfinished_state(tmp_path):
    root = tmp_path / "sft"
    checkpoints = []
    for index in range(5):
        block = root / f"block-{index:02d}-epoch-05"
        checkpoint = block / "training/checkpoint-final"
        export = checkpoint.with_name("checkpoint-sglang")
        state = block / "training-state"
        for directory in (checkpoint, export, state):
            directory.mkdir(parents=True)
            (directory / "payload").write_text("owned")
        (block / "policy-decisions.jsonl").write_text("trajectory")
        (block / "training/probe-result.json").write_text("metrics")
        if index != 3:
            (state / "training-state-receipt.json").write_text("{}")
        checkpoints.append(checkpoint)
    # An unrelated outside model and an in-progress write are untouched.
    outside = tmp_path / "other-model"
    outside.mkdir()
    (root / "block-99-epoch-05").symlink_to(outside, target_is_directory=True)
    pending = root / "block-04-epoch-05/training-state.tmp"
    pending.mkdir()
    latest = checkpoints[4].parents[1] / "training-state"
    removed = prune_sft_payloads(root, protected_models=checkpoints[:2] + checkpoints[4:],
                                latest_state=latest)
    assert checkpoints[0].exists() and checkpoints[1].exists() and checkpoints[4].exists()
    assert not checkpoints[2].exists() and not checkpoints[3].exists()
    assert not checkpoints[2].with_name("checkpoint-sglang").exists()
    assert not (checkpoints[0].parents[1] / "training-state").exists()
    assert (checkpoints[3].parents[1] / "training-state").exists()
    assert latest.exists() and pending.exists() and outside.exists()
    assert len(removed) == 7
    for checkpoint in checkpoints:
        assert (checkpoint.parents[1] / "policy-decisions.jsonl").exists()
        assert (checkpoint.parent / "probe-result.json").exists()


def test_retention_requires_complete_replacement_before_deleting(tmp_path):
    root = tmp_path / "sft"
    old = root / "block-01-epoch-05/training/checkpoint-final"
    old.mkdir(parents=True)
    with pytest.raises(ValueError, match="completion receipt"):
        prune_sft_payloads(root, protected_models=(), latest_state=root / "pending")
    assert old.exists()
