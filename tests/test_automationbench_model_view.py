"""Small CPU fixtures for private metadata and shared checkpoint payloads."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/automationbench/prepare_model_view.py"
SPEC = importlib.util.spec_from_file_location("automationbench_model_view", SCRIPT)
helper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(helper)
from scripts.automationbench.prepare_qwen_tool_history_template import ORIGINAL_EXPRESSION, ORIGINAL_SYSTEM_BLOCK
from scripts.automationbench.prepare_qwen_tool_history_template import (
    LEGACY_ASSISTANT_BLOCK, LEGACY_GENERATION_BLOCK,
    OFFICIAL_ASSISTANT_BLOCK, OFFICIAL_GENERATION_BLOCK,
)


def test_legacy_27b_view_repairs_both_private_templates(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    legacy = "\n".join([
        "{{ " + ORIGINAL_EXPRESSION + " }}", ORIGINAL_SYSTEM_BLOCK,
        LEGACY_ASSISTANT_BLOCK, LEGACY_GENERATION_BLOCK,
    ])
    (source / "chat_template.jinja").write_text(legacy)
    (source / "tokenizer_config.json").write_text(json.dumps({"chat_template": "different embedded template"}))
    before = {path.name: path.read_bytes() for path in source.iterdir()}
    private = helper.prepare_model_view(source, tmp_path / "private")
    actual = (private / "chat_template.jinja").read_text()
    assert OFFICIAL_ASSISTANT_BLOCK in actual
    assert OFFICIAL_GENERATION_BLOCK in actual
    assert actual == json.loads((private / "tokenizer_config.json").read_text())["chat_template"]
    assert {path.name: path.read_bytes() for path in source.iterdir()} == before


@pytest.mark.parametrize("has_jinja,has_embedded_template", [(True, True), (True, False), (False, True)])
def test_model_view_preserves_source_and_uses_one_private_template(tmp_path, has_jinja, has_embedded_template):
    source = tmp_path / "source"
    source.mkdir()
    template = "{{ " + ORIGINAL_EXPRESSION + " }}\n" + ORIGINAL_SYSTEM_BLOCK
    metadata = {"tokenizer_class": "ExampleTokenizer", "other": "preserved"}
    if has_jinja:
        (source / "chat_template.jinja").write_text(template)
    if has_embedded_template:
        metadata["chat_template"] = template
    (source / "tokenizer_config.json").write_text(json.dumps(metadata))
    (source / "config.json").write_text('{"model_type":"qwen3_5"}')
    (source / "model.safetensors").write_bytes(b"example checkpoint payload")
    (source / "tokenizer.json").write_text("{}")
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    private = helper.prepare_model_view(source, tmp_path / "private")
    assert {p.name: p.read_bytes() for p in source.iterdir()} == before
    assert (private / "model.safetensors").is_symlink()
    assert (private / "model.safetensors").resolve() == source / "model.safetensors"
    assert (private / "tokenizer.json").is_symlink()
    assert not (private / "config.json").is_symlink()
    assert (private / "config.json").read_bytes() == before["config.json"]
    assert not (private / "tokenizer_config.json").is_symlink()
    assert not (private / "chat_template.jinja").is_symlink()
    actual = json.loads((private / "tokenizer_config.json").read_text())
    assert actual["other"] == "preserved"
    assert actual["chat_template"] == (private / "chat_template.jinja").read_text()
    assert "args_value is none or args_value is boolean" in actual["chat_template"]
    with pytest.raises(FileExistsError):
        helper.prepare_model_view(source, private)


def test_model_view_cli_accepts_embedded_template(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ " + ORIGINAL_EXPRESSION + " }}\n" + ORIGINAL_SYSTEM_BLOCK}))
    destination = tmp_path / "private"
    subprocess.run([sys.executable, str(SCRIPT), str(source), str(destination)], check=True)
    assert (destination / "chat_template.jinja").is_file()


def test_missing_template_does_not_create_destination(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "tokenizer_config.json").write_text("{}")
    destination = tmp_path / "private"
    with pytest.raises(ValueError, match="source requires"):
        helper.prepare_model_view(source, destination)
    assert not destination.exists()
