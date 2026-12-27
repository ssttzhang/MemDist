from pathlib import Path
from types import SimpleNamespace

from memdist.benchmarks.alfworld import official
from memdist.benchmarks.memrl import MemRLBatchResult


def test_official_factory_passes_the_backend_to_rollout(
    monkeypatch, alfworld_manifest: Path
) -> None:
    selection = official.load_case_selection(alfworld_manifest)
    cases = [
        SimpleNamespace(case_id=case_id)
        for case_id in {
            *selection.development_panel,
            *selection.test_cases,
            *(case for batch in selection.discovery_batches for case in batch),
        }
    ]
    backend = SimpleNamespace(list_cases=lambda: cases)
    monkeypatch.setattr(
        official,
        "import_module",
        lambda name: SimpleNamespace(OfficialALFWorldBackend=lambda path: backend),
    )
    seen: list[object] = []

    def execute(environment, model_id, case_ids, memory_access, purpose):
        seen.append(environment)
        return MemRLBatchResult(
            run={
                "episode_results": [
                    {
                        "outcome": {
                            "failure_class": "success",
                            "per_case_results": [{"case_id": case_id, "status": "pass"}],
                        }
                    }
                    for case_id in case_ids
                ]
            }
        )

    adapter = official.build_official_adapter(
        config_path=Path("/alfworld/config.yaml"),
        control_manifest=alfworld_manifest,
        execute=execute,
        apply_memory_carry=lambda carry: None,
        teacher_headroom_denominator=10,
        student_headroom_denominator=20,
    )
    cases = adapter.development_cases()
    batch = adapter.rollout(
        model_id="model",
        case_ids=cases,
        memory_access="none",
        purpose="student",
    )

    assert seen == [backend]
    assert batch.outcomes.successes == len(cases)
    assert len(cases) == 140
    assert len(adapter.test_cases()) == 134
    assert adapter.teacher_headroom_denominator == 10
    assert adapter.student_headroom_denominator == 20
