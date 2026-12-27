from __future__ import annotations

import importlib
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from memdist.benchmarks.webshop.environment import WebShopAssets
from memdist.benchmarks.webshop.environment import runtime as webshop_runtime
from memdist.benchmarks.webshop.environment.prepare import product_to_document, validate_downloads


def _asset_tree(tmp_path: Path) -> WebShopAssets:
    data_dir = tmp_path / "data"
    index_dir = tmp_path / "search_engine" / "indexes"
    data_dir.mkdir(parents=True)
    index_dir.mkdir(parents=True)
    (data_dir / "items_shuffle_1000.json").write_text("[]", encoding="utf-8")
    (data_dir / "items_ins_v2_1000.json").write_text("{}", encoding="utf-8")
    (data_dir / "items_human_ins.json").write_text("{}", encoding="utf-8")
    (index_dir / "segments_1").write_bytes(b"fixture")
    return WebShopAssets.from_root(tmp_path)


def test_assets_validate_formal_layout(tmp_path: Path) -> None:
    assets = _asset_tree(tmp_path)
    assets.validate()
    assert assets.data_dir == tmp_path / "data"
    assert assets.index_dir == tmp_path / "search_engine" / "indexes"


def test_assets_reject_missing_data_or_lucene_segments(tmp_path: Path) -> None:
    assets = WebShopAssets.from_root(tmp_path)
    with pytest.raises(FileNotFoundError, match="items_shuffle_1000"):
        assets.validate()

    assets = _asset_tree(tmp_path)
    (assets.index_dir / "segments_1").unlink()
    with pytest.raises(FileNotFoundError, match="no segments file"):
        assets.validate()


def test_configure_vendor_paths_is_explicit(tmp_path: Path) -> None:
    assets = _asset_tree(tmp_path)
    utils = SimpleNamespace()
    engine = SimpleNamespace()

    product_path = webshop_runtime._configure_vendor_paths(utils, engine, assets)

    assert product_path == str(assets.data_dir / "items_shuffle_1000.json")
    assert str(assets.data_dir / "items_ins_v2_1000.json") == engine.DEFAULT_ATTR_PATH
    assert str(assets.data_dir / "items_human_ins.json") == utils.HUMAN_ATTR_PATH
    assert str(assets.index_dir.parent) == engine.SEARCH_INDEX_ROOT


def test_formal_constructor_rejects_partial_catalog(tmp_path: Path) -> None:
    assets = _asset_tree(tmp_path)
    with pytest.raises(ValueError, match="num_products must be None"):
        webshop_runtime.create_text_environment(assets, seed=42, num_products=100)


def test_upstream_index_document_conversion_is_exact() -> None:
    product = {
        "asin": "B012345678",
        "Title": "Travel Mug",
        "Description": "Vacuum insulated",
        "BulletPoints": ["Keeps drinks warm", "unused second bullet"],
        "options": {"color": ["blue", "red"], "size": ["12 oz"]},
    }
    assert product_to_document(product) == {
        "id": "B012345678",
        "contents": (
            "travel mug vacuum insulated keeps drinks warm "
            "color: blue, red, and size: 12 oz"
        ),
        "product": product,
    }


def test_download_validation_checks_upstream_top_level_types(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "items_shuffle_1000.json").write_text("[]", encoding="utf-8")
    (data_dir / "items_ins_v2_1000.json").write_text("{}", encoding="utf-8")
    (data_dir / "items_human_ins.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="expected dict"):
        validate_downloads(data_dir)


def test_vendor_has_no_seed_or_browser_runtime_imports() -> None:
    vendor_root = (
        Path(webshop_runtime.__file__).parent / "vendor" / "web_agent_site"
    )
    forbidden = re.compile(
        r"(^|\s)(from|import)\s+(agent_system|ray|selenium|web_agent_site)(\s|\.|$)",
        re.MULTILINE,
    )
    for path in vendor_root.rglob("*.py"):
        assert forbidden.search(path.read_text(encoding="utf-8")) is None, path


@pytest.mark.skipif(
    not (
        os.environ.get("MEMDIST_WEBSHOP_ASSET_ROOT")
        and os.environ.get("MEMDIST_WEBSHOP_LEGACY_ROOT")
    ),
    reason="real WebShop assets and legacy source were not supplied",
)
def test_real_legacy_and_vendored_reset_search_click_score_are_equal() -> None:
    """Conditional real-data parity, including the bounded purchase reward."""

    pytest.importorskip("pyserini")
    pytest.importorskip("gym")
    pytest.importorskip("spacy")
    legacy_root = Path(os.environ["MEMDIST_WEBSHOP_LEGACY_ROOT"]).resolve()
    sys.path.insert(0, str(legacy_root))
    try:
        legacy_module = importlib.import_module("web_agent_site.envs")
        legacy_env = legacy_module.WebAgentTextEnv(
            observation_mode="text",
            file_path=str(legacy_root / "data" / "items_shuffle_1000.json"),
            seed=42,
            num_products=None,
            human_goals=0,
        )
        new_env = webshop_runtime.create_text_environment(
            WebShopAssets.from_root(os.environ["MEMDIST_WEBSHOP_ASSET_ROOT"]),
            seed=42,
        )

        legacy_observation, _ = legacy_env.reset(seed=42, session=0)
        new_observation, _ = new_env.reset(seed=42, session=0)
        assert new_observation == legacy_observation
        assert new_env.get_available_actions() == legacy_env.get_available_actions()

        for action in ("search[shirt]",):
            legacy_step = legacy_env.step(action)
            new_step = new_env.step(action)
            assert new_step[:3] == legacy_step[:3]
            assert new_env.get_available_actions() == legacy_env.get_available_actions()

        product = next(
            value
            for value in legacy_env.get_available_actions()["clickables"]
            if re.fullmatch(r"[A-Za-z0-9]{10}", value)
        )
        for action in (f"click[{product}]", "click[buy now]"):
            legacy_step = legacy_env.step(action)
            new_step = new_env.step(action)
            assert new_step[:3] == legacy_step[:3]
            assert 0.0 <= new_step[1] <= 1.0
    finally:
        sys.path.remove(str(legacy_root))
