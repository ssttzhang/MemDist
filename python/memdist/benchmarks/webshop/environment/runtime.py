"""Path-explicit construction of the vendored WebShop text simulator."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DATA_FILENAMES = (
    "items_shuffle_1000.json",
    "items_ins_v2_1000.json",
    "items_human_ins.json",
)

_CONSTRUCTION_LOCK = threading.RLock()


@dataclass(frozen=True)
class WebShopAssets:
    """External WebShop data and Lucene index used by the formal small catalog."""

    data_dir: Path
    index_dir: Path

    @classmethod
    def from_root(cls, root: str | Path) -> WebShopAssets:
        root_path = Path(root).expanduser().resolve()
        return cls(
            data_dir=root_path / "data",
            index_dir=root_path / "search_engine" / "indexes",
        )

    def validate(self) -> None:
        missing = [name for name in DATA_FILENAMES if not (self.data_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"WebShop data directory {self.data_dir} is missing: {', '.join(missing)}"
            )
        if not self.index_dir.is_dir():
            raise FileNotFoundError(f"WebShop Lucene index is missing: {self.index_dir}")
        if not any(self.index_dir.glob("segments_*")):
            raise FileNotFoundError(
                f"WebShop Lucene index has no segments file: {self.index_dir}"
            )


def _configure_vendor_paths(utils: Any, engine: Any, assets: WebShopAssets) -> str:
    """Point upstream's module-level path settings at explicit assets."""

    product_path = str(assets.data_dir / DATA_FILENAMES[0])
    attribute_path = str(assets.data_dir / DATA_FILENAMES[1])
    human_path = str(assets.data_dir / DATA_FILENAMES[2])
    utils.DEFAULT_FILE_PATH = product_path
    utils.DEFAULT_ATTR_PATH = attribute_path
    utils.HUMAN_ATTR_PATH = human_path
    engine.DEFAULT_FILE_PATH = product_path
    engine.DEFAULT_ATTR_PATH = attribute_path
    engine.HUMAN_ATTR_PATH = human_path
    engine.SEARCH_INDEX_ROOT = str(assets.index_dir.parent)
    return product_path


def create_text_environment(
    assets: WebShopAssets,
    *,
    seed: int,
    num_products: int | None = None,
    human_goals: int = 0,
    server: Any | None = None,
) -> Any:
    """Create the exact text-mode simulator used by the formal WebShop run.

    Upstream WebShop keeps its data and index paths in module globals.  The
    lock makes path configuration plus construction atomic, matching the
    previous adapter's cross-backend construction lock.  Once constructed,
    a session no longer reads these globals.
    """

    assets.validate()
    if num_products is not None:
        raise ValueError(
            "The delivered formal WebShop environment uses the complete small-1k "
            "catalog and its `indexes` Lucene index; num_products must be None"
        )
    with _CONSTRUCTION_LOCK:
        from .vendor.web_agent_site import utils
        from .vendor.web_agent_site.engine import engine
        from .vendor.web_agent_site.envs import WebAgentTextEnv

        product_path = _configure_vendor_paths(utils, engine, assets)
        return WebAgentTextEnv(
            observation_mode="text",
            file_path=product_path,
            seed=seed,
            num_products=num_products,
            human_goals=human_goals,
            server=server,
        )
