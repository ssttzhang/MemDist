#!/usr/bin/env python3
"""ScienceWorld supervision selection for fresh and resumed SFT."""
from __future__ import annotations
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

def _load_labels() -> ModuleType:
    path = Path(__file__).resolve().parent / "thought_labels.py"
    spec = importlib.util.spec_from_file_location("_scienceworld9_dropthought_labels", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load reviewed 9B label adapter: {path}")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    if not callable(getattr(module, "tokenize_trajectory_thought_conditioning", None)):
        raise RuntimeError(f"reviewed 9B label adapter lacks tokenizer: {path}")
    return module

def _drop_tokenize(tokenizer: object, record: object, max_length: int, *, labels: ModuleType, production_tokenize: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    return labels.tokenize_trajectory_thought_conditioning(tokenizer, record, max_length, arm="drop_thought", base_tokenize=production_tokenize)

def _configure_supervision(probe: ModuleType) -> str:
    mode = os.environ.get("SCIENCEWORLD_SFT_SUPERVISION", "drop_current_thought")
    if mode not in {"drop_current_thought", "thought_action"}:
        raise ValueError(f"unknown SCIENCEWORLD_SFT_SUPERVISION: {mode!r}")
    if mode == "drop_current_thought":
        labels = _load_labels()
        production = probe._tokenize_trajectory
        probe._tokenize_trajectory = lambda tokenizer, record, max_length: _drop_tokenize(
            tokenizer, record, max_length, labels=labels, production_tokenize=production
        )
    # Full supervision uses the production assistant-token mask, including Thought.
    # It must not use keep_thought: that arm leaves Thought visible but unlabelled.
    return mode

def _trainer_module(argv: list[str]) -> str:
    """Route official MoE and exported MoE continuations through the DCP adapter."""
    from memdist.runtime.train import _local_model_type, _trainer_module as production_trainer_module

    def argument(flag: str) -> str | None:
        if flag not in argv:
            return None
        index = argv.index(flag)
        if index + 1 >= len(argv):
            raise ValueError(f"missing value for {flag}")
        return argv[index + 1]

    model_path = argument("--model-path")
    if model_path is None:
        raise ValueError("missing --model-path")
    resume_state = argument("--resume-training-state")
    if resume_state and _local_model_type(Path(model_path)) in {
        "qwen3_5_moe", "qwen3_5_moe_text"
    }:
        return "memdist.sft.qwen35_moe_dcp_resume"
    return production_trainer_module({
        "MODEL_PATH": model_path,
        "RESUME_TRAINING_STATE": resume_state or "",
    })

def main() -> int:
    from memdist.sft import probe
    mode = _configure_supervision(probe)
    print(f"SCIENCEWORLD_SFT_SUPERVISION={mode}", flush=True)
    if _trainer_module(sys.argv[1:]) == "memdist.sft.qwen35_moe_dcp_resume":
        from memdist.sft.qwen35_moe_dcp_resume import main as trainer_main
    else:
        from memdist.sft.trainer import main as trainer_main
    result = trainer_main()
    return 0 if result is None else int(result)

if __name__ == "__main__":
    raise SystemExit(main())
