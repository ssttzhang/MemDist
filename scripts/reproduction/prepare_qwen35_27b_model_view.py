#!/usr/bin/env python3
"""Prepare an isolated Qwen3.5-27B model view with a local chat template.

The source model is never modified and large files are represented by symlinks.
Use ``--template`` to provide a locally reviewed official Jinja template; when
omitted, the source ``chat_template.jinja`` (or tokenizer metadata) is used.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

# Model exporters commonly require these small metadata files to be regular
# files.  Copying them also makes the view independent of metadata symlinks.
_REGULAR_METADATA = {
    "config.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
}


def _template_text(source: Path, template: Path | None) -> str:
    if template is not None:
        text = template.read_text(encoding="utf-8")
    else:
        template_file = source / "chat_template.jinja"
        if template_file.is_file():
            text = template_file.read_text(encoding="utf-8")
        else:
            metadata = json.loads((source / "tokenizer_config.json").read_text(encoding="utf-8"))
            text = metadata.get("chat_template")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("the selected source/template does not contain a Jinja chat template")
    return text


def prepare_model_view(source: Path, destination: Path, template: Path | None = None) -> Path:
    """Create *destination* without changing *source* and return its path."""
    source = source.expanduser().resolve()
    destination = destination.expanduser().absolute()
    if not source.is_dir():
        raise ValueError(f"source model is not a directory: {source}")
    if destination.resolve() == source:
        raise ValueError("destination must differ from the source model")
    tokenizer_path = source / "tokenizer_config.json"
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"source tokenizer_config.json is missing: {tokenizer_path}")
    template_text = _template_text(source, template.expanduser().resolve() if template else None)
    tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    if not isinstance(tokenizer, dict):
        raise ValueError("tokenizer_config.json must contain a JSON object")
    tokenizer["chat_template"] = template_text
    destination.mkdir(parents=True, exist_ok=False)
    for item in source.iterdir():
        if item.name in {"chat_template.jinja", "tokenizer_config.json"}:
            continue
        target = destination / item.name
        if item.name in _REGULAR_METADATA and item.is_file():
            shutil.copyfile(item, target)
        else:
            target.symlink_to(item.resolve(), target_is_directory=item.is_dir())
    (destination / "chat_template.jinja").write_text(template_text, encoding="utf-8")
    (destination / "tokenizer_config.json").write_text(
        json.dumps(tokenizer, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="complete local Qwen3.5-27B model directory")
    parser.add_argument("destination", type=Path, help="new isolated model-view directory")
    parser.add_argument(
        "--template",
        type=Path,
        default=None,
        help="local official chat_template.jinja; defaults to the source model template",
    )
    args = parser.parse_args()
    print(prepare_model_view(args.source, args.destination, args.template))


if __name__ == "__main__":
    main()
