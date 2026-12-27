#!/usr/bin/env python3
"""Create a fresh private HF view sharing weights and owning corrected tool history."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.automationbench.prepare_qwen_tool_history_template import prepare_template


# Existing model exporters require these small metadata files to be regular files.
# Match the isolated ALF model-view helper without copying checkpoint payloads.
EXPORT_METADATA = {
    "config.json", "model.safetensors.index.json", "preprocessor_config.json",
    "video_preprocessor_config.json",
}


def prepare_model_view(source: Path, destination: Path) -> Path:
    """Leave source intact; use the same corrected template for serving and SFT."""
    source = Path(source).resolve()
    destination = Path(destination).absolute()
    if not source.is_dir():
        raise ValueError(f"source model is not a directory: {source}")
    if destination.resolve() == source:
        raise ValueError("private destination must differ from the source model")
    tokenizer = json.loads((source / "tokenizer_config.json").read_text(encoding="utf-8"))
    template_path = source / "chat_template.jinja"
    template = (
        template_path.read_text(encoding="utf-8")
        if template_path.is_file() else tokenizer.get("chat_template")
    )
    if not isinstance(template, str):
        raise ValueError("source requires a text Jinja file or tokenizer_config.chat_template")
    corrected = prepare_template(template)
    tokenizer["chat_template"] = corrected
    destination.mkdir(parents=True, exist_ok=False)
    for item in source.iterdir():
        if item.name in {"chat_template.jinja", "tokenizer_config.json"}:
            continue
        target = destination / item.name
        if item.name in EXPORT_METADATA:
            shutil.copyfile(item, target)
        else:
            target.symlink_to(item.resolve(), target_is_directory=item.is_dir())
    (destination / "chat_template.jinja").write_text(corrected, encoding="utf-8")
    (destination / "tokenizer_config.json").write_text(
        json.dumps(tokenizer, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="complete source HF model")
    parser.add_argument("destination", type=Path, help="new private model directory")
    args = parser.parse_args()
    destination = prepare_model_view(args.source, args.destination)
    print(f"Prepared private model view: {destination}")


if __name__ == "__main__":
    main()
