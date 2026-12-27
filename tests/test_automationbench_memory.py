"""Behavioral tests for the AutomationBench binding to stock MemRL."""

import json

import pytest

from memdist.benchmarks.automationbench.memory import AutomationBenchMemorySession, ReflectionBudgetExhausted
from memdist.contracts import MemoryCarry
from memrl.memory.errors import FormingError


class Embedder:
    model_id = "fixture"
    model_version = "v1"
    dimension = 2
    dtype = "f4"
    normalized = True

    def embed(self, text):
        return [1.0, 0.0]


def session(tmp_path, reflector=None):
    return AutomationBenchMemorySession(
        tmp_path,
        Embedder(),
        reflector
        or (lambda system, user: "Check the observed contact identifier before updating."),
    )


def test_grounding_stock_q_read_only_and_duplicate_learning(tmp_path):
    seen = []
    s = session(
        tmp_path,
        lambda system, user: (
            seen.append(json.loads(user.split("\n", 1)[1])) or "Reuse only observed identifiers."
        ),
    )
    messages = [
        {"role": "system", "content": "Use tools", "assertions": "SECRET"},
        {"role": "user", "content": "Update contact"},
        {
            "role": "tool",
            "tool_call_id": "c",
            "content": "contact not found",
            "world_state": "SECRET",
        },
    ]
    ids = s.learn(episode_id="e1", task_name="t1", messages=messages, score=0.5)
    assert s.count == 1
    assert "SECRET" not in json.dumps(seen)
    assert seen[0]["aggregate_score"] == 0.5
    injected = s.recall("Update contact", read_only=True)
    assert injected.memory_ids == list(ids)
    before = list(s.store.iter_events())
    assert (
        s.learn(
            episode_id="read-only",
            task_name="t1",
            messages=[],
            score=1,
            selection=injected,
            read_only=True,
        )
        == ()
    )
    assert list(s.store.iter_events()) == before
    assert not s.store.list_utilities()
    messages = [
        {"role": "system", "content": injected.injected_text},
        {"role": "user", "content": "Update another contact"},
    ]
    s.learn(episode_id="e2", task_name="t2", messages=messages, score=1, selection=injected)
    utility = s.store.list_utilities()[0]
    assert utility.value == pytest.approx(0.3)  # stock Q <- Q + alpha * (1-Q)
    assert utility.visits == 1
    before = list(s.store.iter_events())
    s.learn(episode_id="e2", task_name="t2", messages=messages, score=1, selection=injected)
    assert list(s.store.iter_events()) == before
    neutral = s.recall("Update contact")
    prior = {str(u.memory_id): u.value for u in s.store.list_utilities()}
    s.learn(
        episode_id="e3",
        task_name="t3",
        messages=[
            {"role": "system", "content": neutral.injected_text},
            {"role": "user", "content": "Update contact"},
        ],
        score=0.5,
        selection=neutral,
    )
    for utility in s.store.list_utilities():
        # Graded score .5 maps to neutral reward, not the full-failure reward.
        assert utility.value == pytest.approx(0.7 * prior.get(str(utility.memory_id), 0.0))
    s.close()


def test_reflection_failure_leaves_learning_atomic(tmp_path):
    s = session(tmp_path)
    s.learn(
        episode_id="e1",
        task_name="t",
        messages=[{"role": "user", "content": "Find contact"}],
        score=1,
    )
    injected = s.recall("Find contact")
    before = list(s.store.iter_events())

    def broken(system, user):
        raise RuntimeError("provider unavailable")

    s.reflector = broken
    with pytest.raises(RuntimeError, match="provider unavailable"):
        s.learn(
            episode_id="e2",
            task_name="t",
            messages=[
                {"role": "system", "content": injected.injected_text},
                {"role": "user", "content": "Find contact"},
            ],
            score=0,
            selection=injected,
        )
    assert list(s.store.iter_events()) == before
    assert s.count == 1
    assert not s.store.list_utilities()
    s.close()


def test_stock_pruning_resets_q_and_survives_reopen(tmp_path):
    s = session(tmp_path)
    for i in range(5):
        s.learn(
            episode_id=f"e{i}",
            task_name=f"t{i}",
            messages=[{"role": "user", "content": f"Update contact {i}"}],
            score=i / 4,
        )
    s.carry(MemoryCarry(5, 4, 0.2, True, True, True))
    assert s.count == 4
    assert all(u.value == 0 and u.visits == 0 for u in s.store.list_utilities())
    old_namespace = s.namespace
    s.close()
    s = session(tmp_path)
    assert s.namespace == old_namespace
    assert s.count == 4
    assert s.recall("Update contact").memory_ids
    s.close()


def test_only_actually_injected_memories_receive_credit(tmp_path):
    s = session(tmp_path)
    s.learn(
        episode_id="e1",
        task_name="t",
        messages=[{"role": "user", "content": "Find contact"}],
        score=1,
    )
    injected = s.recall("Find contact")
    with pytest.raises(ValueError, match="not in the observed request"):
        s.learn(
            episode_id="e2",
            task_name="t",
            messages=[{"role": "user", "content": "Find contact"}],
            score=1,
            selection=injected,
        )
    assert not s.store.list_utilities()
    s.close()


@pytest.mark.parametrize("reason", ["input_context", "model_output_length"])
def test_reflection_budget_skips_new_memory_but_credits_observed_native_score(tmp_path, reason):
    s = session(tmp_path)
    s.learn(episode_id="seed", task_name="t", messages=[{"role": "user", "content": "Find contact"}], score=1)
    injected = s.recall("Find contact")
    def exhausted(system, user):
        raise ReflectionBudgetExhausted(reason, "Measured reflection budget exhausted")
    s.reflector = exhausted
    messages = [{"role": "system", "content": injected.injected_text},
                {"role": "user", "content": "Find contact"}]
    assert s.learn(episode_id="limited", task_name="t", messages=messages, score=1, selection=injected) == ()
    assert s.count == 1
    utility = s.store.list_utilities()[0]
    assert utility.value == pytest.approx(0.3)
    assert utility.visits == 1
    events = list(s.store.iter_events())
    skip = next(e for e in events if e.event.episode_id == "limited" and e.event.operation_id == "episode:limited:reflection")
    assert skip.event.payload["status"] == "skipped_budget"
    assert skip.event.payload["skip_reason"] == reason
    assert skip.event.payload["native_task_score"] == 1
    assert s.learn(episode_id="limited", task_name="t", messages=messages, score=1, selection=injected) == ()
    assert list(s.store.iter_events()) == events
    assert s.store.list_utilities()[0].visits == 1
    s.close()


def test_reflection_schema_failure_still_aborts_without_q_update(tmp_path):
    s = session(tmp_path)
    s.learn(episode_id="seed", task_name="t", messages=[{"role": "user", "content": "Find contact"}], score=1)
    injected = s.recall("Find contact")
    before = list(s.store.iter_events())
    s.reflector = lambda system, user: ""
    with pytest.raises(FormingError, match="no usable text"):
        s.learn(episode_id="bad", task_name="t", messages=[
            {"role": "system", "content": injected.injected_text},
            {"role": "user", "content": "Find contact"},
        ], score=1, selection=injected)
    assert list(s.store.iter_events()) == before
    assert not s.store.list_utilities()
    s.close()


def test_reflection_budget_without_injected_ids_creates_no_q_credit(tmp_path):
    def exhausted(system, user):
        raise ReflectionBudgetExhausted("input_context")
    s = session(tmp_path, exhausted)
    assert s.learn(episode_id="limited", task_name="t", messages=[
        {"role": "user", "content": "Find contact"},
    ], score=0.25) == ()
    assert s.count == 0
    assert not s.store.list_utilities()
    assert s.store.has_operation("episode:limited:memory")
    s.close()


def test_parallel_preparation_is_read_only_and_ordered_commits_match_serial(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    parallel = session(tmp_path / "parallel")
    serial = session(tmp_path / "serial")
    for bank in (parallel, serial):
        bank.learn(episode_id="seed", task_name="t", messages=[
            {"role": "user", "content": "Find contact"}], score=1)
    selection = parallel.recall("Find contact")
    serial_selection = serial.recall("Find contact")
    scores = (1.0, 0.0)
    def arguments(index, selected):
        return dict(episode_id=f"e{index}", task_name="t", score=scores[index],
                    messages=[{"role": "system", "content": selected.injected_text},
                              {"role": "user", "content": "Find contact"}], selection=selected)
    barrier = threading.Barrier(2)
    threads = []
    def reflect(system, user):
        threads.append(threading.get_ident())
        barrier.wait(timeout=3)  # Fails if the writer lock serializes provider calls.
        return "Check the observed contact identifier before updating."
    before = list(parallel.store.iter_events())
    artifacts = sorted(str(p) for p in parallel.bank_root.rglob('*') if p.is_file())
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(parallel.prepare_reflection, **arguments(i, selection), reflector=reflect)
                   for i in range(2)]
        prepared = [future.result(timeout=5) for future in futures]
    assert len(set(threads)) == 2
    assert list(parallel.store.iter_events()) == before
    assert sorted(str(p) for p in parallel.bank_root.rglob('*') if p.is_file()) == artifacts
    for i in range(2):
        parallel.learn(**arguments(i, selection), prepared_reflection=prepared[i])
        serial.learn(**arguments(i, serial_selection))
    def projection(bank):
        entries = bank.store.list_memory_entries(bank.namespace)
        episodes = {str(entry.memory_id): entry.provenance.episode_id for entry in entries}
        return ([entry.provenance.episode_id for entry in entries],
                [(episodes[str(u.memory_id)], u.value, u.visits) for u in bank.store.list_utilities()],
                [(e.event.episode_id, e.event.event_type) for e in bank.store.iter_events()])
    assert projection(parallel) == projection(serial)
    # Replay a prepared response after its commit; neither artifacts nor Q change.
    events = list(parallel.store.iter_events())
    parallel.learn(**arguments(1, selection), prepared_reflection=prepared[1])
    assert list(parallel.store.iter_events()) == events
    assert projection(parallel) == projection(serial)
    parallel.close()
    serial.close()


def test_prepared_reflection_cannot_be_committed_to_changed_evidence(tmp_path):
    bank = session(tmp_path)
    args = dict(episode_id="e", task_name="t", messages=[{"role": "user", "content": "Find contact"}], score=1)
    prepared = bank.prepare_reflection(**args)
    with pytest.raises(ValueError, match="differs"):
        bank.learn(**dict(args, score=0), prepared_reflection=prepared)
    assert bank.count == 0 and not bank.store.list_utilities()
    bank.close()


def test_prepare_read_only_and_infrastructure_error_never_reflect(tmp_path):
    bank = session(tmp_path, lambda *args: pytest.fail("reflection is forbidden"))
    for flag in ("read_only", "infrastructure_error"):
        assert bank.prepare_reflection(episode_id="e", task_name="t", messages=[], score=1,
                                       **{flag: True}) is None
    assert bank.count == 0
    bank.close()
