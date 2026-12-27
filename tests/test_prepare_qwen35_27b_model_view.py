from __future__ import annotations

import json
from pathlib import Path

from scripts.reproduction.prepare_qwen35_27b_model_view import prepare_model_view


def _source(root: Path, template: str = "{{ messages }}") -> Path:
    root.mkdir()
    (root / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": template, "other": 7}), encoding="utf-8"
    )
    (root / "chat_template.jinja").write_text(template, encoding="utf-8")
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    (root / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    return root


def test_default_template_does_not_modify_source(tmp_path: Path) -> None:
    source = _source(tmp_path / "source")
    before = (source / "tokenizer_config.json").read_bytes()
    destination = prepare_model_view(source, tmp_path / "view")

    assert (source / "tokenizer_config.json").read_bytes() == before
    assert (destination / "chat_template.jinja").read_text(encoding="utf-8") == "{{ messages }}"
    assert (destination / "model-00001-of-00001.safetensors").is_symlink()
    assert not (destination / "config.json").is_symlink()
    assert (
        json.loads((destination / "tokenizer_config.json").read_text())["chat_template"]
        == "{{ messages }}"
    )


def test_explicit_template_is_used_and_source_is_unchanged(tmp_path: Path) -> None:
    source = _source(tmp_path / "source", "old")
    template = tmp_path / "official.jinja"
    template.write_text("official", encoding="utf-8")
    destination = prepare_model_view(source, tmp_path / "view", template)

    assert (destination / "chat_template.jinja").read_text(encoding="utf-8") == "official"
    assert (
        json.loads((destination / "tokenizer_config.json").read_text())["chat_template"]
        == "official"
    )
    assert (source / "chat_template.jinja").read_text(encoding="utf-8") == "old"
