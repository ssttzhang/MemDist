"""WebShop train, development and test cases from the fixed product split."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

SPLITS = ("train", "valid", "test")
DevelopmentSource = Literal["valid", "train_product_disjoint", "legacy_index_test109"]


@dataclass(frozen=True)
class WebshopCaseSelection:
    discovery_batches: tuple[tuple[str, ...], ...]
    development_panel: tuple[str, ...]
    validation_cases: tuple[str, ...]
    test_cases: tuple[str, ...]
    development_product_asins: tuple[str, ...]
    excluded_train_product_asins: tuple[str, ...]


def _case_id(split: str, goal_index: int) -> str:
    return f"webshop:{split}:{goal_index:06d}"


def load_case_selection(
    manifest_path: Path,
    goals: Sequence[Mapping[str, object]],
    *,
    outer_count: int = 10,
    discovery_batch_size: int = 512,
    development_panel_size: int = 128,
    development_source: DevelopmentSource = "valid",
) -> WebshopCaseSelection:
    """Map the canonical synthetic catalog onto the fixed product split.

    Product ASINs, rather than shuffled integer ranges, define the split.  The
    same canonical goal index is therefore the same task in every worker.
    """

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    catalog = manifest["catalog"]
    if catalog["human_goals"] is not False or len(goals) != int(catalog["goal_count"]):
        raise ValueError("WebShop manifest and canonical synthetic catalog differ")

    split_asins = {name: set(manifest["splits"][name]["asins"]) for name in SPLITS}
    if any(
        split_asins[left] & split_asins[right]
        for left in SPLITS
        for right in SPLITS
        if left < right
    ):
        raise ValueError("WebShop products occur in more than one split")

    indices: dict[str, list[int]] = {name: [] for name in SPLITS}
    for index, goal in enumerate(goals):
        asin = goal.get("asin")
        assigned = [name for name in SPLITS if asin in split_asins[name]]
        if len(assigned) != 1:
            raise ValueError(f"WebShop goal {index} is not assigned to exactly one split")
        indices[assigned[0]].append(index)

    for name in SPLITS:
        expected = int(manifest["splits"][name]["goal_count"])
        if len(indices[name]) != expected:
            raise ValueError(
                f"WebShop {name} split has {len(indices[name])} goals, expected {expected}"
            )

    seed = int(catalog["catalog_seed"])
    required = outer_count * discovery_batch_size
    if required > len(indices["train"]):
        raise ValueError("WebShop train split is too small for the requested campaign")
    development_product_asins: tuple[str, ...] = ()
    excluded_train_product_asins: tuple[str, ...] = ()
    validation_indices = indices["valid"]
    test_indices = indices["test"]
    if development_source == "valid":
        train_pool = indices["train"]
        development = np.random.RandomState(seed).choice(
            indices["valid"], size=development_panel_size, replace=False
        ).tolist()
        development_split = "valid"
    elif development_source == "legacy_index_test109":
        # Reproduce the historical WebShop difficulty (eval=0..499 and
        # train=500..6909), but never expose a product from the sealed test109.
        # Ten test cases fall in the old eval range and 99 in the old train
        # range for catalog_seed=42, yielding train/valid/test=6311/490/109.
        sealed_test = set(test_indices)
        validation_indices = [index for index in range(500) if index not in sealed_test]
        train_pool = [
            index for index in range(500, len(goals)) if index not in sealed_test
        ]
        if any(goals[index].get("asin") in split_asins["test"] for index in train_pool):
            raise ValueError("sealed WebShop test product leaked into legacy train")
        if any(
            goals[index].get("asin") in split_asins["test"]
            for index in validation_indices
        ):
            raise ValueError("sealed WebShop test product leaked into legacy validation")
        development = np.random.RandomState(seed).choice(
            validation_indices, size=development_panel_size, replace=False
        ).tolist()
        development_split = "valid"
    elif development_source == "train_product_disjoint":
        # Reserve complete products, rather than only cases, so no discovery
        # trajectory can expose the product represented by a gate case.  At
        # most the train surplus may be reserved: the historical campaign
        # still consumes exactly ``outer_count * discovery_batch_size`` cases.
        reserve_limit = len(indices["train"]) - required
        if development_panel_size > reserve_limit:
            raise ValueError(
                "WebShop train split has insufficient surplus for a disjoint control panel"
            )
        by_asin: dict[str, list[int]] = {}
        train_asins = split_asins["train"]
        for index in indices["train"]:
            asin = goals[index].get("asin")
            if not isinstance(asin, str) or asin not in train_asins:
                raise ValueError(f"WebShop train goal {index} has a malformed ASIN")
            by_asin.setdefault(asin, []).append(index)

        product_order = np.random.RandomState(seed).permutation(sorted(by_asin)).tolist()
        reserved_indices: list[int] = []
        reserved_asins: list[str] = []
        for asin_value in product_order:
            asin = str(asin_value)
            product_indices = by_asin[asin]
            if len(reserved_indices) + len(product_indices) > reserve_limit:
                continue
            reserved_asins.append(asin)
            reserved_indices.extend(product_indices)
            if len(reserved_indices) >= development_panel_size:
                break
        if len(reserved_indices) < development_panel_size:
            raise ValueError(
                "WebShop train products cannot form the requested disjoint control panel"
            )

        reserved = set(reserved_asins)
        train_pool = [
            index for index in indices["train"] if goals[index].get("asin") not in reserved
        ]
        development = np.random.RandomState(seed).permutation(reserved_indices).tolist()[
            :development_panel_size
        ]
        development_product_asins = tuple(
            sorted({str(goals[index]["asin"]) for index in development})
        )
        excluded_train_product_asins = tuple(reserved_asins)
        development_split = "train"
    else:
        raise ValueError(f"unsupported WebShop development source: {development_source}")

    train = np.random.RandomState(seed).permutation(train_pool).tolist()
    if required > len(train):
        raise ValueError("WebShop product-disjoint control leaves too few discovery cases")
    discovery = tuple(
        tuple(_case_id("train", index) for index in train[start : start + discovery_batch_size])
        for start in range(0, required, discovery_batch_size)
    )
    return WebshopCaseSelection(
        discovery_batches=discovery,
        development_panel=tuple(
            _case_id(development_split, int(index)) for index in development
        ),
        validation_cases=tuple(_case_id("valid", index) for index in validation_indices),
        test_cases=tuple(_case_id("test", index) for index in test_indices),
        development_product_asins=development_product_asins,
        excluded_train_product_asins=excluded_train_product_asins,
    )
