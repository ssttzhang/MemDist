"""Recovery uses committed work once; synthetic fixtures are not benchmark scores."""

import json
import sqlite3

import pytest

from memdist.config import AutomationBenchConfig, RunConfig, RuntimeConfig
from memdist.benchmarks.automationbench.data import AutomationBenchSelection
from memdist.benchmarks.automationbench.recovery import prepare_recovery
from memrl.experiment.scheduler import stable_id


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(tmp_path):
    source = tmp_path / "previous"
    target = tmp_path / "recovered"
    settings = AutomationBenchConfig(
        split_manifest=tmp_path / "split.json", worker_command=["python", "worker.py"],
        chat_template=tmp_path / "template.jinja", train_per_outer=4,
        control_size=2, max_outers=1,
    )
    previous = RunConfig(
        benchmark="automationbench", model=tmp_path / "model", embedding_model=tmp_path / "embedding",
        data_root=tmp_path / "data", output_dir=source, automationbench=settings,
        runtime=RuntimeConfig(gpus=[0], episode_batch_size=2),
    )
    cases = ("simple.a", "sales.b", "support.c", "hr.d")
    selection = AutomationBenchSelection((cases,), ("valid.a", "valid.b"), ("test.a",), cases)
    write(source / "config.json", previous.model_dump(mode="json"))
    write(source / "plan.json", {"discovery_batches": selection.discovery_batches, "control_panel": selection.control_panel})
    write(source / "memory/current.json", {"generation": 0})
    bank = source / "memory/generation-0000"
    bank.mkdir()
    connection = sqlite3.connect(bank / "events.sqlite")
    connection.execute("CREATE TABLE events(episode_id TEXT,operation_id TEXT,event_type TEXT,payload_json TEXT)")
    run_id = stable_id("automationbench", str(source))
    for batch in (1, 2, 3):
        group = cases if batch < 3 else cases[:2]
        for case in group:
            eid = stable_id(run_id, str(batch), case, str(41 + batch))
            connection.execute("INSERT INTO events VALUES(?,?,?,?)", (eid, f"episode:{eid}:memory", "memories_committed", "{}"))
            connection.execute("INSERT INTO events VALUES(?,?,?,?)", (eid, f"episode:{eid}:utility", "utilities_updated", '{"estimates":[{}]}'))
        if batch < 3:
            native_paths = []
            for case, score in zip(cases, (0.25, 0.5, 1, 0), strict=True):
                native = source / "episodes" / f"native-{batch}-{case}"
                messages = [{"role": "user", "content": f"Task {case}"}]
                write(native / "native-result.json", {"tasks": [{"name": case, "score": score, "passed": score == 1, "messages": messages}]})
                write(native / "worker-status.json", {"provider_errors": [], "auxiliary_calls": []})
                (native / "provider-exchanges.jsonl").write_text(json.dumps({
                    "request": {"messages": messages, "model": "model", "seed": 41 + batch, "temperature": 0.8},
                    "response": {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Done"}}]},
                }) + "\n")
                native_paths.append(str(native / "native-result.json"))
            write(source / "episodes" / f"batch-{batch:04d}.json", {
                "batch": batch, "purpose": "discovery", "memory_access": "read_write",
                "seed": 41 + batch, "case_ids": cases, "task_scores": [0.25, 0.5, 1, 0],
                "model_id": str(previous.model), "memory_entries": batch * 4,
                "temperature": 0.8,
                "native_results": native_paths,
            })
    for index, case in enumerate(cases[:2]):
        episode = source / "episodes" / f"native-{index}"
        messages = [{"role": "user", "content": f"Task {case}"}]
        write(episode / "native-result.json", {"tasks": [{"name": case, "score": 0.5, "passed": False, "messages": messages}]})
        write(episode / "worker-status.json", {"provider_errors": [], "auxiliary_calls": []})
        exchange = {"request": {"messages": messages, "model": "model", "seed": 44, "temperature": 0.8},
                    "response": {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Done"}}]}}
        (episode / "provider-exchanges.jsonl").write_text(json.dumps(exchange) + "\n")
        request_id = str(index + 1) * 64
        write(bank / "artifacts/sha256" / request_id[:2] / request_id, {
            "user_prompt": "Observed AutomationBench episode:\n" + json.dumps({"task_name": case, "messages": messages, "aggregate_score": 0.5})})
        eid = stable_id(run_id, "3", case, "44")
        connection.execute("INSERT INTO events VALUES(?,?,?,?)", (eid, f"episode:{eid}:reflection", "memory_reflection_finished",
                           json.dumps({"reflection": {"assembled_request_artifact": request_id}})))
    connection.commit()
    connection.close()
    target.mkdir()
    config = previous.model_copy(update={"output_dir": target, "automationbench": settings.model_copy(update={"recovery_from": source})})
    return config, selection, source, run_id


def test_recovery_rejects_changed_no_tool_rule(tmp_path):
    config, selection, source, _ = fixture(tmp_path)
    previous = json.loads((source / "config.json").read_text())
    previous["automationbench"].pop("no_tool_turn_limit")
    write(source / "config.json", previous)
    config.automationbench.no_tool_turn_limit = 1
    with pytest.raises(ValueError, match="no_tool_turn_limit"):
        prepare_recovery(config, selection)


def test_replays_complete_batches_and_partial_group_without_writes(tmp_path):
    config, selection, source, run_id = fixture(tmp_path)
    before = (source / "memory/generation-0000/events.sqlite").read_bytes()
    recovery = prepare_recovery(config, selection)
    assert recovery.run_id == run_id
    for index in (1, 2):
        batch = recovery.completed_batch(index, selection.discovery_batches[0], str(config.model))
        assert batch.memory_entries == index * 4
        assert batch.metrics["task_scores"] == (0.25, 0.5, 1, 0)
    assert recovery.completed_batch(3, selection.discovery_batches[0], str(config.model)) is None
    cached = recovery.cached_group(3, selection.discovery_batches[0][:2])
    assert tuple(e["task_id"] for e in cached.episodes) == selection.discovery_batches[0][:2]
    assert cached.injected_memory_counts == (1, 1)
    assert recovery.cached_group(3, selection.discovery_batches[0][2:]) is None
    assert (source / "memory/generation-0000/events.sqlite").read_bytes() == before
    assert (config.output_dir / "memory/generation-0000/events.sqlite").read_bytes() == before


def test_rejects_changed_frozen_group_size(tmp_path):
    config, selection, _, _ = fixture(tmp_path)
    config.runtime.episode_batch_size = 4
    with pytest.raises(ValueError, match="group size"):
        prepare_recovery(config, selection)
    assert not (config.output_dir / "memory").exists()


def test_rejects_missing_native_evidence_for_committed_case(tmp_path):
    config, selection, source, _ = fixture(tmp_path)
    (source / "episodes/native-0/provider-exchanges.jsonl").unlink()
    with pytest.raises(ValueError, match="unique successful"):
        prepare_recovery(config, selection)


def test_rejects_different_trajectory_even_if_task_seed_match(tmp_path):
    config, selection, source, _ = fixture(tmp_path)
    path = source / "episodes/native-0/native-result.json"
    document = json.loads(path.read_text())
    document["tasks"][0]["messages"][0]["content"] = "Different observed trajectory"
    write(path, document)
    with pytest.raises(ValueError, match="committed Memory evidence"):
        prepare_recovery(config, selection)


def test_rejects_duplicate_successful_candidates(tmp_path):
    import shutil
    config, selection, source, _ = fixture(tmp_path)
    shutil.copytree(source / "episodes/native-0", source / "episodes/duplicate")
    with pytest.raises(ValueError, match="unique successful"):
        prepare_recovery(config, selection)


def test_rejects_cached_full_batch_with_prior_auxiliary_output(tmp_path):
    config, selection, source, _ = fixture(tmp_path)
    path = source / "episodes/native-1-simple.a/worker-status.json"
    status = json.loads(path.read_text())
    status["auxiliary_calls"] = ["unapproved historical helper"]
    write(path, status)
    with pytest.raises(ValueError, match="auxiliary errors"):
        prepare_recovery(config, selection)


def post_teacher_fixture(tmp_path):
    config, selection, source, run_id = fixture(tmp_path)
    cases = selection.discovery_batches[0]
    bank = source / "memory/generation-0000/events.sqlite"
    connection = sqlite3.connect(bank)
    def native(batch, case, seed, temperature, score):
        directory = source / "episodes" / f"audit-{batch}-{case}"
        messages = [{"role": "user", "content": f"Task {case}"}]
        write(directory / "native-result.json", {"tasks": [{"name": case, "score": score, "passed": score == 1, "messages": messages}]})
        write(directory / "worker-status.json", {"provider_errors": [], "auxiliary_calls": []})
        (directory / "provider-exchanges.jsonl").write_text(json.dumps({
            "request": {"messages": messages, "model": "model", "seed": seed, "temperature": temperature},
            "response": {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Done"}}]},
        }) + "\n")
        return str(directory / "native-result.json")
    for batch in (3, 4, 5):
        paths = []
        for index, case in enumerate(cases):
            if batch == 3 and index < 2:
                paths.append(str(source / "episodes" / f"native-{index}/native-result.json"))
            else:
                eid = stable_id(run_id, str(batch), case, str(41 + batch))
                connection.execute("INSERT INTO events VALUES(?,?,?,?)", (eid, f"episode:{eid}:memory", "memories_committed", "{}"))
                connection.execute("INSERT INTO events VALUES(?,?,?,?)", (eid, f"episode:{eid}:utility", "utilities_updated", '{"estimates":[{}]}'))
                paths.append(native(batch, case, 41 + batch, 0.8, 0.5))
        write(source / "episodes" / f"batch-{batch:04d}.json", {
            "batch": batch, "purpose": "discovery", "memory_access": "read_write", "seed": 41 + batch,
            "case_ids": cases, "task_scores": [0.5] * 4, "model_id": str(config.model),
            "memory_entries": batch * 4, "temperature": 0.8, "native_results": paths,
        })
    for offset, (access, seed) in enumerate((a, s) for a in ("none", "read_only") for s in config.automationbench.evaluation_seeds):
        batch = 6 + offset
        scores = [0, 0.5] if access == "none" else [1, 0.5]
        paths = [native(batch, case, seed, config.automationbench.validation_temperature, score)
                 for case, score in zip(selection.control_panel, scores, strict=True)]
        write(source / "episodes" / f"batch-{batch:04d}.json", {
            "batch": batch, "purpose": "teacher", "memory_access": access, "seed": seed,
            "case_ids": selection.control_panel, "task_scores": scores, "model_id": str(config.model),
            "memory_entries": 20, "temperature": config.automationbench.validation_temperature, "native_results": paths,
        })
    connection.commit()
    connection.close()
    previous = json.loads((source / "config.json").read_text())
    previous["output_dir"] = str(source / "a-different-recovery-run")
    write(source / "config.json", previous)
    write(source / "recovery.json", {"run_id": run_id})
    return config, selection, source, run_id


def test_post_teacher_recovery_preserves_lineage_and_replays_all_six_audits(tmp_path):
    config, selection, source, run_id = post_teacher_fixture(tmp_path)
    recovery = prepare_recovery(config, selection)
    assert recovery.run_id == run_id
    assert len(recovery.completed_receipts) == 5
    assert len(recovery.readonly_receipts) == 6
    assert recovery.completed_batch(6, selection.discovery_batches[0], str(config.model)) is None
    for receipt in recovery.readonly_receipts:
        result = recovery.cached_readonly_batch(
            receipt["batch"], selection.control_panel, model_id=str(config.model),
            access=receipt["memory_access"], purpose="teacher", seed=receipt["seed"],
            temperature=config.automationbench.validation_temperature,
        )
        assert result.metrics["task_scores"] == tuple(receipt["task_scores"])
        assert result.memory_entries == 20
        assert recovery.readonly_receipt(receipt["batch"]) == receipt
    assert recovery.cached_readonly_batch(12, selection.discovery_batches[0], str(config.model), "none", "acquisition", 10042, 0.8) is None


def test_post_teacher_replay_refuses_changed_call_and_incomplete_audit(tmp_path):
    config, selection, source, _ = post_teacher_fixture(tmp_path)
    recovery = prepare_recovery(config, selection)
    with pytest.raises(ValueError, match="requested call"):
        recovery.cached_readonly_batch(6, selection.control_panel, str(config.model), "read_only", "teacher", 1001, 0.4)
    (source / "episodes/batch-0011.json").unlink()
    with pytest.raises(ValueError, match="six complete"):
        prepare_recovery(config, selection)
