"""Behavioral coverage of the native session boundary and reflection transport."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

from memdist.benchmarks.automationbench.session import AutomationBenchSession
from memdist.benchmarks.automationbench.memory import ReflectionBudgetExhausted
from memrl.contracts.runtime import MemoryContext


class Memory:
    def __init__(self):
        self.count = 0
        self.learned = []
        self.recalled = []

    def recall(self, query, read_only=False, episode_id=None):
        assert isinstance(query, str)
        self.recalled.append((query, read_only, self.count))
        return MemoryContext(injected_text="")

    def learning_completed(self, episode_id):
        return False

    def prepare_reflection(self, **kwargs):
        return None

    def learn(self, **kwargs):
        self.learned.append(kwargs)
        self.count += 1


class Native:
    def __init__(self):
        self.calls = []
        self.fail = None
        self.bad_score = None
        self.prompt = None

    def describe(self, cases):
        return [
            {
                "task_name": case,
                "prompt": self.prompt
                if self.prompt is not None
                else [
                    {"role": "system", "content": "Use public tools"},
                    {"role": "user", "content": f"Request {case}"},
                ],
            }
            for case in cases
        ]

    def run(self, case, memory, **kwargs):
        self.calls.append((case, memory, kwargs))
        if case == self.fail:
            raise RuntimeError("provider unavailable")
        return {
            "task_id": case,
            "score": 1 if self.bad_score is None else self.bad_score,
            "success": True,
            "status": "completed",
            "messages": [{"role": "user", "content": f"Request {case}"}],
            "native_result_path": f"/{case}/result.json",
        }


def session(tmp_path):
    obj = AutomationBenchSession.__new__(AutomationBenchSession)
    obj.config = SimpleNamespace(
        output_dir=tmp_path,
        policy_model_id="current-policy",
        runtime=SimpleNamespace(
            episode_batch_size=2, policy_base_port=19000, policy_replica_count=2,
            replica_capacity=8,
        ),
    )
    obj.root = tmp_path / "episodes"
    obj.root.mkdir()
    obj.settings = SimpleNamespace(
        seed=42,
        evaluation_seeds=(42, 43, 44),
        temperature=0.7,
        validation_temperature=0,
        context_length=65536,
        records_dir=None,
    )
    obj.pool = SimpleNamespace(ensure=lambda model: None)
    obj.memory, obj.native = Memory(), Native()
    obj.train_case_ids = frozenset(("t1", "t2", "t3", "t4"))
    obj.run_id, obj.batch_index, obj.discovery_index = "run", 0, 0
    obj.prompts = {}
    return obj


def test_validation_replicates_pair_seeds_without_memory_updates(tmp_path):
    obj = session(tmp_path)
    teacher = obj.execute("parent", ("v1", "v2"), "read_only", "teacher")
    student = obj.execute("student", ("v1", "v2"), "none", "student")
    assert teacher.metrics["validation_replicates"] == 3
    assert student.metrics["validation_replicates"] == 3
    assert [call[2]["seed"] for call in obj.native.calls[:6]] == [42, 42, 43, 43, 44, 44]
    assert [call[2]["seed"] for call in obj.native.calls[6:]] == [42, 42, 43, 43, 44, 44]
    assert all(call[2]["temperature"] == 0 for call in obj.native.calls)
    assert all(read_only for _, read_only, _ in obj.memory.recalled)
    assert obj.memory.learned == []


def test_timeout_retains_panel_score_and_skips_memory_learning(tmp_path):
    obj = session(tmp_path)
    original = obj.native.run

    def run(case, memory, **kwargs):
        episode = original(case, memory, **kwargs)
        if case == 't2':
            episode.update(score=.75, success=False, discard_trajectory=True,
                           budget_stop_reason='wall_clock_timeout', messages=[])
        return episode

    obj.native.run = run
    batch = obj.execute('parent', ('t1', 't2', 't3', 't4'), 'read_write', 'discovery')
    assert batch.outcomes.case_ids == ('t1', 't2', 't3', 't4')
    assert batch.outcomes.passed == (True, False, True, True)
    assert batch.metrics['task_scores'] == (1., .75, 1., 1.)
    assert [row['task_name'] for row in obj.memory.learned] == ['t1', 't3', 't4']
    receipt = json.loads((obj.root / 'batch-0001.json').read_text())
    assert receipt['timeout_case_ids'] == ['t2']
    assert receipt['case_successes'] == [True, False, True, True]


def test_rest_acquisition_extracts_only_native_successes_without_memory(tmp_path):
    obj = session(tmp_path)
    obj.run_id = "a" * 64
    original = obj.native.run

    def run(case, memory, **kwargs):
        assert memory is None
        episode = original(case, memory, **kwargs)
        if case == "t1":
            episode["provider_exchanges"] = [{
                "request": {"messages": episode["messages"]},
                "response": {"choices": [
                    {"finish_reason": "stop", "message": {"role": "assistant", "content": "Done."}},
                ]},
            }]
        elif case == "t2":
            episode.update(success=False, budget_stop_reason="wall_clock_timeout", discard_trajectory=True)
        elif case == "t3":
            episode.update(score=.75, success=False)
        else:
            episode.update(success=False, budget_stop_reason="request_timeout")
        return episode

    obj.native.run = run
    cases = ("t1", "t2", "t3", "t4")
    first = obj.execute_rest_attempt("parent", cases, outer=1, attempt=10)
    second = obj.execute_rest_attempt("e5", cases, outer=2, attempt=1)
    for batch, outer in ((first, 1), (second, 2)):
        assert batch.outcomes.passed == (True, False, False, False)
        assert batch.metrics["timeout_case_ids"] == ("t2", "t4")
        record, = batch.trajectories
        assert (record.case_id, record.source_epoch_index, record.outcome) == ("t1", outer, "pass")
        assert record.decision_contexts[0][-1].content == "Done."
    assert first.trajectories[0].record_id != second.trajectories[0].record_id
    assert {call[2]["seed"] for call in obj.native.calls[:4]} == {10051}
    assert {call[2]["seed"] for call in obj.native.calls[4:]} == {10052}
    assert obj.memory.recalled == obj.memory.learned == []
    assert obj.execute_acquisition("parent", cases, "none", 0).trajectories == ()


def test_discovery_freezes_recall_per_episode_batch(tmp_path):
    obj = session(tmp_path)
    obj.execute("parent", ("t1", "t2", "t3", "t4"), "read_write", "discovery")
    assert [count for _, _, count in obj.memory.recalled] == [0, 0, 2, 2]
    assert obj.memory.count == 4
    assert all(call[2]["seed"] == 42 for call in obj.native.calls)
    assert obj.prompts["t1"] == "Request t1"


@pytest.mark.parametrize(
    ("access", "purpose"),
    [("none", "student"), ("read_only", "teacher"), ("none", "acquisition")],
)
def test_readonly_rollout_refills_workers_across_groups(tmp_path, access, purpose):
    obj = session(tmp_path)
    cases = ("t1", "t2", "t3", "t4", "t5")
    obj.train_case_ids = frozenset(cases)
    obj.config.runtime.policy_replica_count = 3
    third_started = threading.Event()
    lock = threading.Lock()
    active = peak = 0
    original_run = obj.native.run

    def run(case, memory, **kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            if case == "t1":
                assert third_started.wait(timeout=3), "next group must refill the free worker"
            elif case == "t3":
                third_started.set()
            return original_run(case, memory, **kwargs)
        finally:
            with lock:
                active -= 1

    obj.native.run = run
    batch = obj._batch("parent", cases, access, purpose, seed=1001, temperature=0.4)
    assert batch.outcomes.case_ids == cases
    assert batch.metrics["task_scores"] == (1.0,) * len(cases)
    assert peak == 2
    assert obj.memory.learned == []
    assert obj.memory.count == 0
    calls = {case: kwargs for case, _, kwargs in obj.native.calls}
    assert [calls[case]["base_url"] for case in cases] == [
        f"http://127.0.0.1:{19000 + index % 2}/v1" for index in range(len(cases))
    ]
    assert all(call["seed"] == 1001 and call["temperature"] == 0.4 for call in calls.values())
    manifests = [json.loads(path.read_text()) for path in sorted(obj.root.glob("group-*.json"))]
    assert [manifest["offset"] for manifest in manifests] == [0, 2, 4]
    assert [case for manifest in manifests for case in manifest["case_ids"]] == list(cases)
    assert [len(manifest["episode_ids"]) for manifest in manifests] == [2, 2, 1]


def test_readonly_refill_failure_keeps_batch_uncommitted(tmp_path):
    obj = session(tmp_path)
    obj.native.fail = "t2"
    with pytest.raises(RuntimeError, match="provider unavailable"):
        obj._batch("parent", ("t1", "t2", "t3", "t4"), "none", "student",
                   seed=1001, temperature=0.4)
    assert obj.memory.learned == []
    assert not (obj.root / "batch-0001.json").exists()


def test_recovery_reuses_committed_discovery_without_duplicate_learning(tmp_path):
    from memdist.benchmarks.automationbench.recovery import CachedDiscoveryGroup, DiscoveryRecovery

    obj = session(tmp_path)
    obj.memory.count = 6
    cases = ("t1", "t2", "t3", "t4")
    earlier = Native()
    cached_episodes = tuple(earlier.run(case, None) for case in cases[:2])
    receipt = {
        "batch": 1, "purpose": "discovery", "memory_access": "read_write",
        "case_ids": list(cases), "model_id": "parent", "task_scores": [1.0] * 4,
        "memory_entries": 4, "elapsed_seconds": 17.5,
    }
    obj.recovery = DiscoveryRecovery(
        tmp_path / "previous", "old-run", (receipt,), 2, cases[:2],
        CachedDiscoveryGroup(cached_episodes, (1, 1)),
    )
    first = obj.execute("parent", cases, "read_write", "discovery")
    assert first.memory_entries == 4
    assert obj.memory.count == 6
    assert obj.native.calls == [] and obj.memory.learned == [] and obj.memory.recalled == []
    replay = json.loads((obj.root / "batch-0001.json").read_text())
    assert replay["recovery_replay"] and replay["source_elapsed_seconds"] == 17.5
    assert replay["elapsed_seconds"] == 0.0
    second = obj.execute("parent", cases, "read_write", "discovery")
    assert second.memory_entries == 8 and second.outcomes.case_ids == cases
    assert [call[0] for call in obj.native.calls] == ["t3", "t4"]
    assert [call[2]["seed"] for call in obj.native.calls] == [43, 43]
    assert len(obj.memory.learned) == 2
    partial = json.loads((obj.root / "batch-0002.json").read_text())
    assert partial["recovered_case_ids"] == ["t1", "t2"]


def test_student_acquisition_needs_scores_without_sft_conversion(tmp_path, monkeypatch):
    obj = session(tmp_path)

    def must_not_extract(*args, **kwargs):
        raise AssertionError("student baseline must not become an SFT target")

    monkeypatch.setattr("memdist.benchmarks.automationbench.session.record_from_episode", must_not_extract)
    batch = obj.execute_acquisition("parent", ("t1", "t2"), "none", 0)
    assert json.loads((obj.root / "batch-0001.json").read_text())["student_reward_ceiling"] == 1.0
    assert batch.metrics["task_scores"] == (1.0, 1.0)
    assert batch.trajectories == () and obj.memory.learned == []


def test_recovery_replays_three_seed_validation_without_native_calls(tmp_path):
    from memdist.benchmarks.automationbench.recovery import DiscoveryRecovery

    obj = session(tmp_path)
    obj.batch_index = 5
    obj.discovery_index = 5
    obj.memory.count = 160
    cases = ("v1", "v2")
    receipts = tuple({
        "batch": index, "purpose": "teacher", "memory_access": "none", "model_id": "parent",
        "case_ids": list(cases), "task_scores": [0.25, 0.5], "memory_entries": 160,
        "seed": seed, "temperature": 0, "elapsed_seconds": 20,
    } for index, seed in enumerate(obj.settings.evaluation_seeds, 6))
    obj.recovery = DiscoveryRecovery(
        source=tmp_path / "previous", run_id="old-run", completed_receipts=(),
        partial_batch_id=12, partial_cases=(), partial_group=None, readonly_receipts=receipts,
    )
    batch = obj.execute("parent", cases, "none", "teacher")
    assert batch.metrics["task_score"] == 0.375
    assert batch.metrics["validation_replicates"] == 3
    assert obj.batch_index == 8 and obj.memory.count == 160
    assert obj.native.calls == [] and obj.memory.learned == [] and obj.memory.recalled == []


def test_provider_failure_cannot_partially_commit_current_group(tmp_path):
    obj = session(tmp_path)
    obj.native.fail = "t2"
    with pytest.raises(RuntimeError, match="provider unavailable"):
        obj.execute("parent", ("t1", "t2"), "read_write", "discovery")
    assert obj.memory.learned == []


def test_native_result_validation_precedes_memory_updates(tmp_path):
    obj = session(tmp_path)
    obj.native.bad_score = True
    with pytest.raises(ValueError, match="native score"):
        obj.execute("parent", ("t1", "t2"), "read_write", "discovery")
    assert obj.memory.learned == []


@pytest.mark.parametrize(
    "prompt",
    [
        "plain string",
        [{"role": "user", "content": None}],
        [{"role": "user", "content": ""}],
        [{"role": "system", "content": "no request"}],
    ],
)
def test_invalid_source_prompt_does_not_start_rollout(tmp_path, prompt):
    obj = session(tmp_path)
    obj.native.prompt = prompt
    with pytest.raises(ValueError):
        obj.execute("parent", ("t1",), "read_write", "discovery")
    assert obj.native.calls == []
    assert obj.prompts == {}
    assert obj.memory.learned == []


class Raw:
    def __init__(self, content="Grounded reusable experience", finish="stop"):
        self.request_body = (
            b'{"model":"current-policy","chat_template_kwargs":{"enable_thinking":false}}'
        )
        self.response_body = b'{"choices":[{"message":{"content":"Grounded reusable experience"}}]}'
        self.http_response = SimpleNamespace(
            request=SimpleNamespace(content=self.request_body),
            content=self.response_body,
            status_code=200,
            headers={"Authorization": "secret-not-to-be-captured"},
        )
        self.response = SimpleNamespace(
            usage=SimpleNamespace(
                model_dump=lambda **_: {
                    "prompt_tokens": 12,
                    "completion_tokens": 3,
                    "total_tokens": 15,
                }
            ),
            choices=[
                SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=content))
            ],
        )

    def parse(self):
        return self.response


def reflector_session(tmp_path, raw):
    obj = session(tmp_path)
    obj.counter = SimpleNamespace(count_messages=lambda messages: sum(len(m["content"]) for m in messages))
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if isinstance(raw, Exception):
            raise raw
        return raw

    obj.reflection_client = SimpleNamespace(
        base_url="http://127.0.0.1:19000/v1",
        chat=SimpleNamespace(
            completions=SimpleNamespace(with_raw_response=SimpleNamespace(create=create))
        )
    )
    return obj, calls


def test_reflection_captures_exact_transport_and_usage_without_headers(tmp_path):
    raw = Raw()
    obj, calls = reflector_session(tmp_path, raw)
    assert obj.reflect("system", "user") == "Grounded reusable experience"
    folder = next((tmp_path / "reflection").iterdir())
    assert (folder / "request.json").read_bytes() == raw.request_body
    assert (folder / "response.json").read_bytes() == raw.response_body
    metadata = json.loads((folder / "metadata.json").read_text())
    assert metadata["usage"]["total_tokens"] == 15
    assert metadata["status"] == "completed"
    assert metadata["elapsed_seconds"] >= 0
    assert metadata["replica_index"] == 0
    assert metadata["base_url"] == "http://127.0.0.1:19000/v1"
    from datetime import datetime
    assert datetime.fromisoformat(metadata["started_at"]).utcoffset().total_seconds() == 0
    assert "secret-not-to-be-captured" not in "".join(p.read_text() for p in folder.iterdir())
    assert calls[0] == json.loads((folder / "parameters.json").read_text())
    assert calls[0]["seed"] == 42
    assert calls[0]["temperature"] == 0
    assert calls[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


@pytest.mark.parametrize(
    "content,finish",
    [(None, "stop"), ("", "stop"), ({"wrong": "type"}, "stop"), ("partial reflection", "length")],
)
def test_bad_reflection_keeps_transport_evidence_and_fails(tmp_path, content, finish):
    obj, _ = reflector_session(tmp_path, Raw(content, finish))
    with pytest.raises(ValueError, match="empty|output budget"):
        obj.reflect("system", "user")
    folder = next((tmp_path / "reflection").iterdir())
    assert (folder / "request.json").exists()
    assert (folder / "response.json").exists()
    expected_status = "skipped_budget" if finish == "length" else "error"
    assert json.loads((folder / "metadata.json").read_text())["status"] == expected_status


def test_reflection_context_budget_stops_before_provider_call(tmp_path):
    obj, calls = reflector_session(tmp_path, Raw())
    obj.counter = SimpleNamespace(count_messages=lambda messages: obj.settings.context_length)
    with pytest.raises(ReflectionBudgetExhausted) as error:
        obj.reflect("system", "user")
    assert error.value.reason == "input_context"
    assert calls == []
    folder = next((tmp_path / "reflection").iterdir())
    assert not (folder / "request.json").exists()
    assert json.loads((folder / "metadata.json").read_text())["skip_reason"] == "input_context"


def test_http_error_retains_exact_response(tmp_path):
    error = RuntimeError("provider rejected context")
    raw = Raw()
    error.response = raw.http_response
    error.response.status_code = 400
    obj, _ = reflector_session(tmp_path, error)
    with pytest.raises(RuntimeError, match="provider rejected"):
        obj.reflect("system", "user")
    folder = next((tmp_path / "reflection").iterdir())
    assert (folder / "response.json").read_bytes() == raw.response_body
    assert json.loads((folder / "metadata.json").read_text())["http_status"] == 400


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("no_tool_turn_limit", [1, 3])
def test_session_passes_configured_thinking_to_native_runtime(tmp_path, monkeypatch, thinking, no_tool_turn_limit):
    import sys
    from unittest.mock import MagicMock
    from memdist.benchmarks.automationbench import session as module

    credentials = tmp_path / "runtime/credentials"
    credentials.mkdir(parents=True)
    (credentials / "qwen-vllm.key").write_text("local-test")
    runtime = SimpleNamespace(policy_base_port=19000, policy_replica_count=1, embedding_port=19001,
                              thinking_enabled=thinking)
    settings = SimpleNamespace(worker_command=["worker"], max_steps=50,
        max_output_tokens=4096, temperature=0.8, seed=42, timeout_seconds=1200,
        context_management="none", no_tool_turn_limit=no_tool_turn_limit)
    memory = SimpleNamespace(max_count=3, min_similarity=None, score_margin=1.0,
                             min_selected_count=0)
    config = SimpleNamespace(output_dir=tmp_path / "run", runtime_dir=tmp_path / "runtime",
        automationbench=settings, runtime=runtime, data_root=tmp_path,
        policy_model_id="policy", embedding_model=tmp_path / "embedding", model=tmp_path / "model",
        memory=memory)
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=MagicMock()))
    for name in ("OpenAiEmbeddingProvider", "CredentialBroker", "NativeTokenizerCounter",
                 "AutomationBenchMemorySession"):
        monkeypatch.setattr(module, name, MagicMock())
    native = MagicMock()
    monkeypatch.setattr(module, "NativeAutomationBenchRuntime", native)
    module.AutomationBenchSession(config, MagicMock(), ("train.a",))
    assert native.call_args.kwargs["extra_request"] == {
        "thinking_enabled": thinking, "context_management": "none",
        "no_tool_turn_limit": no_tool_turn_limit}


def test_reflections_route_across_policy_replicas_without_parameter_changes(tmp_path):
    obj, _ = reflector_session(tmp_path, Raw())
    calls = [[], [], []]
    def client(index):
        def create(**kwargs):
            calls[index].append(kwargs)
            return Raw()
        return SimpleNamespace(base_url=f"http://127.0.0.1:{19000 + index}/v1",
            chat=SimpleNamespace(completions=SimpleNamespace(
                with_raw_response=SimpleNamespace(create=create))))
    obj.reflection_clients = [client(i) for i in range(3)]
    for index in range(7):
        assert obj.reflect("system", "user", replica_index=index) == "Grounded reusable experience"
    assert [len(rows) for rows in calls] == [3, 2, 2]
    captures = [json.loads(p.read_text()) for p in (tmp_path / "reflection").glob("*/metadata.json")]
    assert sorted(row["replica_index"] for row in captures) == [0, 0, 0, 1, 1, 2, 2]
    assert {row["base_url"] for row in captures} == {
        f"http://127.0.0.1:{19000 + index}/v1" for index in range(3)}
    parameters = [row for rows in calls for row in rows]
    assert all(row == parameters[0] for row in parameters)
    assert parameters[0]['max_tokens'] == 2048
    assert parameters[0]['temperature'] == 0 and parameters[0]['seed'] == 42
    assert parameters[0]['extra_body'] == {'chat_template_kwargs': {'enable_thinking': False}}


def test_discovery_parallel_reflection_commits_prefix_and_retry_skips_duplicate_q(tmp_path):
    import threading
    from memdist.benchmarks.automationbench.memory import AutomationBenchMemorySession

    class Embedder:
        model_id, model_version, dimension, dtype, normalized = "fixture", "v1", 2, "f4", True
        def embed(self, text):
            return [1.0, 0.0]

    obj = session(tmp_path)
    obj.memory = AutomationBenchMemorySession(tmp_path / "bank", Embedder(), lambda *args: "Seed experience")
    obj.memory.learn(episode_id="seed", task_name="seed", messages=[
        {'role': 'user', 'content': 'Request'}], score=1)
    selection = obj.memory.recall('Request')
    # A partial retry must use the exact original group-start selection.
    obj.memory.recall = lambda *args, **kwargs: selection
    native_run = obj.native.run
    def injected_run(*args, **kwargs):
        episode = native_run(*args, **kwargs)
        episode['injected_memory_message'] = {'role': 'system', 'content': selection.injected_text}
        return episode
    obj.native.run = injected_run
    barrier = threading.Barrier(2)
    seen = []
    completed_second = threading.Event()
    def reflect(system, user, *, replica_index=0):
        evidence = json.loads(user.split('\n', 1)[1])
        seen.append((evidence['task_name'], replica_index))
        barrier.wait(timeout=3)
        if replica_index == 1:
            completed_second.set()
            raise RuntimeError('provider unavailable')
        assert completed_second.wait(timeout=3)
        return 'Observed reusable workflow'
    obj.reflect = reflect
    with pytest.raises(RuntimeError, match='provider unavailable'):
        obj.execute('parent', ('t1', 't2'), 'read_write', 'discovery')
    assert sorted(seen) == [('t1', 0), ('t2', 1)]
    assert obj.memory.count == 2  # first episode commits despite second failure finishing first
    assert obj.memory.store.list_utilities()[0].visits == 1
    first_episode_id = obj.memory.store.list_memory_entries(obj.memory.namespace)[1].provenance.episode_id
    assert obj.memory.learning_completed(first_episode_id)
    saved = json.loads((obj.root / 'group-0001-0000.json').read_text())
    assert saved['selections'] == [selection.model_dump(mode='json')] * 2
    seen.clear()
    def retry_reflect(system, user, *, replica_index=0):
        seen.append(replica_index)
        return 'Observed reusable workflow'
    obj.reflect = retry_reflect
    obj.batch_index = obj.discovery_index = 0
    obj.execute('parent', ('t1', 't2'), 'read_write', 'discovery')
    assert seen == [1]  # no duplicate reflection for the already committed prefix
    assert obj.memory.count == 3
    assert obj.memory.store.list_utilities()[0].visits == 2
    obj.memory.close()
