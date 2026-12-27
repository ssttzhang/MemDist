"""Retire obsolete payloads only inside a newly owned campaign's SFT root."""

from pathlib import Path
import shutil


def prune_sft_payloads(root: Path, *, protected_models, latest_state: Path) -> list[str]:
    root = root.resolve()
    protected = {Path(model).resolve() for model in protected_models}
    latest_state = latest_state.resolve()
    # A complete replacement state must exist before discarding an older resume.
    if not (latest_state / "training-state-receipt.json").is_file():
        raise ValueError("latest SFT state has no completion receipt")
    removed = []
    for block in sorted(root.glob("block-*-epoch-*")):
        if block.is_symlink() or not block.is_dir():
            continue
        state = block / "training-state"
        targets = []
        if (state != latest_state and not state.is_symlink()
                and (state / "training-state-receipt.json").is_file()):
            targets.append(state)
        checkpoint = block / "training/checkpoint-final"
        if checkpoint.resolve() not in protected:
            targets.extend([checkpoint, checkpoint.with_name("checkpoint-sglang")])
        for target in targets:
            if target.is_symlink() or not target.is_dir():
                continue
            target.resolve().relative_to(root)
            shutil.rmtree(target)
            removed.append(str(target))
    return removed
