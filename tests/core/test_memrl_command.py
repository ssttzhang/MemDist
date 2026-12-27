from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from memdist.benchmarks import memrl_command
from memdist.benchmarks.memrl_command import MemorySource, MemRLCommandSession, _RunState
from memdist.contracts import MemoryCarry


class _Contract:
    suite_id = "fake"

    def strip_memory(self, content):
        return content, False

    def assert_training_case(self, case_id):
        return None

    def case_task_family(self, case_id):
        return "fake"

    def masked_assistant_turn_indices(self, *, finish_reason, assistant_contents):
        return ()


def _state(tmp_path: Path, index: int, entries: int) -> _RunState:
    checkpoint = tmp_path / f"checkpoint-{index}"
    artifacts = tmp_path / f"artifacts-{index}"
    return _RunState(
        run={"episode_results": []},
        memory=MemorySource(checkpoint, artifacts, f"manifest-{index}"),
        memory_entries=entries,
        episode_ids=(),
        database=tmp_path / f"events-{index}.sqlite",
        artifact_root=artifacts,
    )


@pytest.mark.parametrize("prune_fraction", [0.2, 0.5])
def test_session_carries_latest_mutable_memory_and_prunes_once(
    tmp_path, monkeypatch, prune_fraction: float
) -> None:
    commands: list[list[str]] = []
    prepared: list[str] = []
    states = iter((_state(tmp_path, 1, 512), _state(tmp_path, 2, 512)))
    monkeypatch.setattr(
        memrl_command.subprocess, "run", lambda command, check: commands.append(command)
    )
    monkeypatch.setattr(memrl_command, "_load_run_state", lambda evidence: next(states))
    session = MemRLCommandSession(
        python=Path("/python"),
        runner=Path("/runner.py"),
        root=tmp_path / "run",
        runner_args=("--resource-registry", "/registry.json"),
        build_config=lambda model, cases, access, purpose, batch: {
            "model": model,
            "cases": cases,
            "access": access,
            "purpose": purpose,
            "batch": batch,
        },
        sft_contract=_Contract(),
        prepare_model=prepared.append,
    )
    session.execute(object(), "base", ("train:1",), "read_write", "discovery")
    session.carry_memory(
        MemoryCarry(
            source_entries=512,
            retained_entries=int(512 * (1.0 - prune_fraction)),
            prune_fraction=prune_fraction,
            reset_utilities=True,
            reset_visit_counts=True,
            reset_retrieval_state=True,
        )
    )
    session.execute(object(), "base", ("train:2",), "read_write", "discovery")

    assert "--memory-checkpoint" not in commands[0]
    assert prepared == ["base", "base"]
    assert commands[1][commands[1].index("--memory-checkpoint") + 1].endswith("checkpoint-1")
    assert commands[1][commands[1].index("--prune-fraction") + 1] == str(
        prune_fraction
    )
    assert session.memory_source == MemorySource(
        tmp_path / "checkpoint-2", tmp_path / "artifacts-2", "manifest-2"
    )


def test_empty_memory_checkpoint_is_not_imported_as_a_seed(tmp_path, monkeypatch) -> None:
    commands: list[list[str]] = []
    states = iter((_state(tmp_path, 1, 0), _state(tmp_path, 2, 0)))
    monkeypatch.setattr(
        memrl_command.subprocess, "run", lambda command, check: commands.append(command)
    )
    monkeypatch.setattr(memrl_command, "_load_run_state", lambda evidence: next(states))
    session = MemRLCommandSession(
        python=Path("/python"),
        runner=Path("/runner.py"),
        root=tmp_path / "run",
        runner_args=(),
        build_config=lambda model, cases, access, purpose, batch: {},
        sft_contract=_Contract(),
    )

    session.execute(object(), "base", ("train:1",), "read_write", "discovery")
    session.execute(object(), "base", ("valid:1",), "read_only", "teacher")

    assert "--memory-checkpoint" not in commands[1]


def test_experimental_batch_runner_arguments_are_not_forwarded_to_benchmark_runner(
    tmp_path, monkeypatch
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(
        memrl_command.subprocess, "run", lambda command, check: commands.append(command)
    )
    monkeypatch.setattr(memrl_command, "_load_run_state", lambda evidence: _state(tmp_path, 1, 0))
    session = MemRLCommandSession(
        python=Path("/python"),
        runner=Path("/runner.py"),
        root=tmp_path / "run",
        batch_runner_args=("--alfworld-dynamic-memory-score-margin", "0.5"),
        runner_args=("--resource-registry", "/registry.json"),
        build_config=lambda model, cases, access, purpose, batch: {},
        sft_contract=_Contract(),
    )

    session.execute(object(), "base", ("valid:1",), "read_only", "teacher")

    assert commands[0][commands[0].index("--alfworld-dynamic-memory-score-margin") + 1] == "0.5"
    assert commands[0][-2:] == ["--resource-registry", "/registry.json"]


def test_webshop_dynamic_batch_runner_argument_is_kept_out_of_benchmark_runner(
    tmp_path, monkeypatch
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(
        memrl_command.subprocess, "run", lambda command, check: commands.append(command)
    )
    monkeypatch.setattr(
        memrl_command,
        "_load_run_state",
        lambda evidence: _state(tmp_path, 1, 0),
    )
    session = MemRLCommandSession(
        python=Path("/python"),
        runner=Path("/runner.py"),
        root=tmp_path / "run",
        batch_runner_args=("--webshop-dynamic-memory-score-margin", "1.0"),
        runner_args=("--resource-registry", "/registry.json"),
        build_config=lambda model, cases, access, purpose, batch: {},
        sft_contract=_Contract(),
    )

    session.execute(object(), "base", ("valid:1",), "read_only", "teacher")

    command = commands[0]
    assert command[command.index("--webshop-dynamic-memory-score-margin") + 1] == "1.0"
    assert command[-2:] == ["--resource-registry", "/registry.json"]


def test_passk_attempt_window_changes_epochs_and_does_not_replay_phase_one(
    tmp_path, monkeypatch
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(
        memrl_command.subprocess, "run", lambda command, check: commands.append(command)
    )
    monkeypatch.setattr(memrl_command, "_load_run_state", lambda evidence: _state(tmp_path, 1, 9))
    monkeypatch.setattr(memrl_command, "_extract_trajectories", lambda *args, **kwargs: ())
    session = MemRLCommandSession(
        python=Path("/python"),
        runner=Path("/runner.py"),
        root=tmp_path / "run",
        runner_args=(),
        build_config=lambda model, cases, access, purpose, batch: {
            "experiment": {"seed": 42, "epochs": 1},
            "cases": list(cases),
        },
        sft_contract=_Contract(),
    )
    session.restore_memory(
        MemorySource(tmp_path / "checkpoint", tmp_path / "artifacts", "manifest"),
        entries=9,
    )

    session.execute_attempts(
        object(),
        "base",
        ("train:1",),
        "read_only",
        "acquisition",
        attempts=5,
        attempt_offset=5,
    )

    config = json.loads(
        (tmp_path / "run" / "batches" / "0001-acquisition" / "experiment.json").read_text()
    )
    assert config["experiment"] == {"epochs": 5, "seed": 47}
    assert commands[0][commands[0].index("--memory-checkpoint") + 1] == str(
        tmp_path / "checkpoint"
    )


@pytest.mark.parametrize("offset", [0, 1, 5, 9])
@pytest.mark.parametrize("policy_seed", [None, 123])
def test_webshop_retry_keeps_catalog_seed(tmp_path, monkeypatch, offset, policy_seed):
    monkeypatch.setattr(memrl_command.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(memrl_command, "_load_run_state", lambda root: _state(tmp_path, 1, 9))
    monkeypatch.setattr(memrl_command, "_extract_trajectories", lambda *a, **kw: ())
    session = MemRLCommandSession(
        python=Path("/python"), runner=Path("/runner.py"), root=tmp_path,
        runner_args=(), sft_contract=_Contract(),
        build_config=lambda *args: {
            "config_schema": "webshop_memrl_experiment/v1",
            "experiment": {"seed": 42, "epochs": 1, "rollout_sampling_seed": policy_seed},
        },
    )
    session.execute_attempts(
        object(), "base", ("webshop:train:006675",), "read_only",
        "acquisition", attempts=1, attempt_offset=offset,
    )
    path = tmp_path / "batches/0001-acquisition/experiment.json"
    doc = json.loads(path.read_text())["experiment"]
    assert doc["seed"] == 42
    assert doc["rollout_sampling_seed"] == (
        (42 if policy_seed is None else policy_seed) + offset if offset else policy_seed
    )


def test_load_run_state_reads_the_exported_memory_checkpoint(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    database = tmp_path / "events.sqlite"
    artifacts = tmp_path / "artifacts"
    checkpoint = tmp_path / "checkpoint"
    connection = sqlite3.connect(database)
    try:
        connection.executescript(
            "CREATE TABLE checkpoints(manifest_hash TEXT, export_path TEXT, up_to_seq INTEGER);"
            "CREATE TABLE memory_entries(memory_id TEXT);"
            "CREATE TABLE episodes(episode_id TEXT, status TEXT);"
        )
        connection.execute(
            "INSERT INTO checkpoints VALUES (?, ?, ?)", ("manifest", str(checkpoint), 4)
        )
        connection.executemany("INSERT INTO memory_entries VALUES (?)", [("m1",), ("m2",)])
        connection.execute("INSERT INTO episodes VALUES ('episode-1', 'complete')")
        connection.execute("INSERT INTO episodes VALUES ('episode-2', 'invalid_log')")
        connection.commit()
    finally:
        connection.close()
    (evidence / "report.json").write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "store_path": str(database),
                        "artifact_path": str(artifacts),
                        "episode_results": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    state = memrl_command._load_run_state(evidence)
    assert state.memory == MemorySource(checkpoint, artifacts, "manifest")
    assert state.memory_entries == 2
    assert state.episode_ids == ("episode-1",)
