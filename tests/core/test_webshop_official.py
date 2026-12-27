from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

from memdist.benchmarks.memrl import MemRLBatchResult
from memdist.benchmarks.webshop import official

MANIFEST = Path(
    str(files("memdist.benchmarks.webshop.environment").joinpath("webshop_product_split_seed42_v1.json"))
)


def _catalog() -> list[dict[str, str]]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    goals: list[dict[str, str]] = []
    for split in ("train", "valid", "test"):
        spec = manifest["splits"][split]
        asins = spec["asins"]
        goals.extend({"asin": asin} for asin in asins)
        goals.extend({"asin": asins[0]} for _ in range(spec["goal_count"] - len(asins)))
    return goals


def test_official_factory_passes_fixed_splits_to_the_memrl_backend(monkeypatch) -> None:
    constructed: list[tuple[tuple[int, ...], dict[int, str]]] = []

    class Backend:
        def __init__(self, data_root, *, case_indices, case_splits=None, seed):
            constructed.append((tuple(case_indices), dict(case_splits or {})))

        def catalog_goals(self):
            return _catalog()

    monkeypatch.setattr(
        official,
        "import_module",
        lambda name: SimpleNamespace(OfficialWebShopBackend=Backend),
    )

    def execute(backend, model_id, case_ids, memory_access, purpose):
        return MemRLBatchResult(
            run={
                "episode_results": [
                    {
                        "outcome": {
                            "failure_class": "success",
                            "per_case_results": [{"case_id": case_id, "status": "pass"}],
                            "task_metrics": {"task_score": 1.0},
                        }
                    }
                    for case_id in case_ids
                ]
            }
        )

    adapter = official.build_official_adapter(
        data_root=Path("/data"),
        split_manifest=MANIFEST,
        execute=execute,
        apply_memory_carry=lambda carry: None,
    )
    cases = adapter.development_cases()[:2]
    batch = adapter.rollout(
        model_id="model",
        case_ids=cases,
        memory_access="none",
        purpose="student",
    )

    assert constructed[0] == ((0,), {})
    assert constructed[1][0] == tuple(int(case.rsplit(":", 1)[1]) for case in cases)
    assert set(constructed[1][1].values()) == {"valid"}
    assert batch.outcomes.successes == len(cases)
    assert batch.metrics["task_score"] == 1.0
    assert len(adapter.test_cases()) == 109


def test_claim_grade_factory_seals_valid_for_terminal_evaluation(monkeypatch) -> None:
    class Backend:
        def __init__(self, data_root, *, case_indices, case_splits=None, seed):
            pass

        def catalog_goals(self):
            return _catalog()

    monkeypatch.setattr(
        official,
        "import_module",
        lambda name: SimpleNamespace(OfficialWebShopBackend=Backend),
    )

    adapter = official.build_official_adapter(
        data_root=Path("/data"),
        split_manifest=MANIFEST,
        execute=lambda *args: None,
        apply_memory_carry=lambda carry: None,
        development_source="train_product_disjoint",
    )

    assert all(case.startswith("webshop:train:") for case in adapter.development_cases())
    assert adapter.terminal_evaluation_split == "valid"
    assert len(adapter.test_cases()) == 1360
    assert all(case.startswith("webshop:valid:") for case in adapter.test_cases())
    assert len(adapter.external_test_panel) == 109
    assert all(case.startswith("webshop:test:") for case in adapter.external_test_panel)
    assert set(adapter.development_product_asins) <= set(
        adapter.excluded_train_product_asins
    )
