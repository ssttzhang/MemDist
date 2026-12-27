"""Download the formal small WebShop data and build its sparse Lucene index."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from . import runtime

DOWNLOADS = {
    "items_shuffle_1000.json": "1EgHdxQ_YxqIQlvvq5iKlCrkEKR6-j0Ib",
    "items_ins_v2_1000.json": "1IduG0xl544V_A_jv3tHXC0kyFi7PnyBu",
    "items_human_ins.json": "14Kb5SPBk_jfdLZ_CDBNitW98QLDlKR5O",
}


def _validate_json(path: Path, expected_type: type[Any]) -> Any:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, expected_type):
        raise ValueError(
            f"{path} has top-level {type(value).__name__}; expected {expected_type.__name__}"
        )
    return value


def validate_downloads(data_dir: Path) -> None:
    _validate_json(data_dir / "items_shuffle_1000.json", list)
    _validate_json(data_dir / "items_ins_v2_1000.json", dict)
    _validate_json(data_dir / "items_human_ins.json", dict)


def download_missing(data_dir: Path) -> None:
    try:
        import gdown
    except ImportError as exc:  # pragma: no cover - installation error path
        raise RuntimeError("install requirements/data.txt before downloading WebShop data") from exc

    data_dir.mkdir(parents=True, exist_ok=True)
    for filename, file_id in DOWNLOADS.items():
        target = data_dir / filename
        if target.is_file():
            continue
        partial = target.with_name(f".{target.name}.partial-{os.getpid()}")
        try:
            result = gdown.download(id=file_id, output=str(partial), quiet=False)
            if result is None or not partial.is_file():
                raise RuntimeError(f"Google Drive download did not produce {filename}")
            os.replace(partial, target)
        finally:
            partial.unlink(missing_ok=True)
    validate_downloads(data_dir)


def product_to_document(product: Mapping[str, Any]) -> dict[str, Any]:
    """Match upstream `convert_product_file_format.py` exactly."""

    option_texts = [
        f"{option_name}: {', '.join(option_contents)}"
        for option_name, option_contents in product.get("options", {}).items()
    ]
    contents = " ".join(
        [
            product["Title"],
            product["Description"],
            product["BulletPoints"][0],
            ", and ".join(option_texts),
        ]
    ).lower()
    return {"id": product["asin"], "contents": contents, "product": product}


def _iter_documents(data_dir: Path) -> Iterable[dict[str, Any]]:
    from .vendor.web_agent_site import utils
    from .vendor.web_agent_site.engine import engine

    assets = runtime.WebShopAssets(
        data_dir=data_dir,
        index_dir=data_dir.parent / "search_engine" / "indexes",
    )
    runtime._configure_vendor_paths(utils, engine, assets)
    products, *_ = engine.load_products(
        filepath=str(data_dir / "items_shuffle_1000.json"),
        human_goals=True,
    )
    return (product_to_document(product) for product in products)


def write_documents(data_dir: Path, resources_dir: Path) -> Path:
    resources_dir.mkdir(parents=True, exist_ok=True)
    destination = resources_dir / "documents.jsonl"
    partial = destination.with_name(f".{destination.name}.partial-{os.getpid()}")
    try:
        with partial.open("w", encoding="utf-8") as handle:
            for document in _iter_documents(data_dir):
                handle.write(json.dumps(document, ensure_ascii=False) + "\n")
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)
    return destination


def _java_major() -> int:
    process = subprocess.run(
        ["java", "-version"], check=False, capture_output=True, text=True
    )
    lines = (process.stderr or process.stdout).splitlines()
    if process.returncode != 0 or not lines:
        raise RuntimeError("Java 11 is required but `java -version` failed")
    try:
        version = lines[0].split('"')[1]
        major = (
            int(version.split(".")[0])
            if not version.startswith("1.")
            else int(version.split(".")[1])
        )
    except (IndexError, ValueError) as exc:
        raise RuntimeError(f"could not parse Java version: {lines[0]}") from exc
    if major != 11:
        raise RuntimeError(f"Pyserini 0.17.0 requires Java 11; found Java {major}")
    return major


def build_index(resources_dir: Path, index_dir: Path) -> None:
    if index_dir.is_dir() and any(index_dir.glob("segments_*")):
        return
    if index_dir.exists():
        raise RuntimeError(f"refusing to replace incomplete existing index: {index_dir}")
    _java_major()
    index_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".indexes-", dir=index_dir.parent))
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pyserini.index.lucene",
                "--collection",
                "JsonCollection",
                "--input",
                str(resources_dir),
                "--index",
                str(staging),
                "--generator",
                "DefaultLuceneDocumentGenerator",
                "--threads",
                "1",
                "--storePositions",
                "--storeDocvectors",
                "--storeRaw",
            ],
            check=True,
        )
        if not any(staging.glob("segments_*")):
            raise RuntimeError("Pyserini completed without a Lucene segments file")
        os.replace(staging, index_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="asset root containing data/ and search_engine/",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="validate downloads but defer document conversion and indexing",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.output_root.expanduser().resolve()
    data_dir = root / "data"
    download_missing(data_dir)
    if args.download_only:
        return 0
    resources_dir = root / "search_engine" / "resources"
    write_documents(data_dir, resources_dir)
    build_index(resources_dir, root / "search_engine" / "indexes")
    print(f"WebShop assets ready: {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
