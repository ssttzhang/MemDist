"""Boundary tests for native actor history and provider failure handling."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import unittest
import tempfile
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("automationbench_native_worker", ROOT / "scripts/automationbench/native_worker.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class NativeWorkerTests(unittest.TestCase):
    def test_real_child_timeout_with_auxiliary_errors_is_isolated(self):
        from memdist.benchmarks.automationbench.runtime import run_native_episode
        from memdist.benchmarks.automationbench.adapter import rollout_batch
        from memdist.benchmarks.automationbench.sft_data import record_from_episode
        code = '''
import json, sys, time
from pathlib import Path
request = json.load(sys.stdin)
output = Path(request["output_dir"])
output.mkdir(parents=True, exist_ok=True)
progress = {"task_id": request["task_id"], "score": .75, "steps": 14, "saved_at": 123,
            "provider_errors": ["ReadTimeout"],
            "auxiliary_errors": [{"error_type": "APITimeoutError", "elapsed_seconds": 180}]}
(output / "timeout-progress.json").write_text(json.dumps(progress))
time.sleep(30)
'''
        with tempfile.TemporaryDirectory() as directory:
            episode = run_native_episode(
                {"operation": "run", "task_id": "simple.timeout", "output_dir": directory},
                worker_command=[sys.executable, "-c", code], timeout_s=1,
            )
            self.assertEqual(episode["score"], .75)
            self.assertFalse(episode["success"])
            self.assertTrue(episode["discard_trajectory"])
            self.assertEqual(episode["auxiliary_errors"][0]["error_type"], "APITimeoutError")
            self.assertEqual(episode["provider_errors"], ["ReadTimeout"])
            self.assertIsNone(record_from_episode(
                episode, train_case_ids=["simple.timeout"], source_run_id="run", source_episode_id="episode"))
            next_episode = {"task_id": "simple.next", "status": "completed", "score": 1., "success": True}
            batch = rollout_batch([episode, next_episode], ("simple.timeout", "simple.next"))
            self.assertEqual(batch.outcomes.passed, (False, True))
            self.assertEqual(batch.metrics["task_scores"], (.75, 1.))

    def test_request_timeout_exit_isolated_but_unrelated_failure_raises(self):
        from memdist.benchmarks.automationbench.runtime import run_native_episode
        from memdist.benchmarks.automationbench.adapter import rollout_batch
        from memdist.benchmarks.automationbench.sft_data import record_from_episode
        code = """
import json, sys
from pathlib import Path
request = json.load(sys.stdin)
output = Path(request["output_dir"])
(output / "timeout-progress.json").write_text(json.dumps({
    "task_id": request["task_id"], "score": 1., "steps": 14, "saved_at": 123}))
(output / "worker-status.json").write_text(json.dumps({
    "provider_errors": [], "auxiliary_errors": [{"error_type": request["error_type"]}]}))
print(request["failure"], file=sys.stderr)
print("ASSERTION ERROR SUMMARY", file=sys.stderr)
sys.exit(1)
"""
        failure = "RuntimeError: Native auxiliary generation failed; inspect auxiliary metadata"
        with tempfile.TemporaryDirectory() as directory:
            request = {"operation": "run", "task_id": "simple.timeout", "output_dir": directory,
                       "error_type": "APITimeoutError", "failure": failure}
            episode = run_native_episode(request, worker_command=[sys.executable, "-c", code])
            self.assertEqual(episode["budget_stop_reason"], "request_timeout")
            self.assertEqual(episode["score"], 1.)
            self.assertFalse(episode["success"])
            batch = rollout_batch([episode], ("simple.timeout",))
            self.assertEqual(batch.outcomes.passed, (False,))
            self.assertEqual(batch.metrics["timeout_case_ids"], ("simple.timeout",))
            self.assertIsNone(record_from_episode(episode, train_case_ids=["simple.timeout"],
                                                 source_run_id="run", source_episode_id="episode"))
            for error_type, message in [("AuthenticationError", failure),
                                        ("APITimeoutError", "RuntimeError: CUDA out of memory")]:
                with self.subTest(error_type=error_type, message=message):
                    request.update(error_type=error_type, failure=message)
                    with self.assertRaisesRegex(RuntimeError, "native worker exited"):
                        run_native_episode(request, worker_command=[sys.executable, "-c", code])

    def test_timeout_keeps_partial_score_and_excludes_training(self):
        from memdist.benchmarks.automationbench.runtime import run_native_episode
        from memdist.benchmarks.automationbench.adapter import rollout_batch
        from memdist.benchmarks.automationbench.sft_data import record_from_episode
        with tempfile.TemporaryDirectory() as directory:
            for score in (.75, 1.0):
                with self.subTest(score=score):
                    Path(directory, 'timeout-progress.json').write_text(json.dumps({
                        'task_id': 'simple.example', 'score': score, 'steps': 4,
                        'saved_at': 123, 'provider_errors': [], 'auxiliary_errors': [],
                    }))
                    request = {'operation': 'run', 'task_id': 'simple.example',
                               'output_dir': directory, 'seed': 1001}
                    with patch('memdist.benchmarks.automationbench.runtime.subprocess.run',
                               side_effect=[subprocess.TimeoutExpired('worker', 1),
                                            SimpleNamespace(returncode=0)]):
                        episode = run_native_episode(request, worker_command=['docker', 'run', '-i', 'worker'], timeout_s=1)
                    self.assertEqual(episode['score'], score)
                    self.assertFalse(episode['success'])
                    self.assertEqual(episode['termination_status'], 'TLE')
                    self.assertTrue(episode['discard_trajectory'])
                    batch = rollout_batch([episode], ('simple.example',))
                    self.assertEqual(batch.outcomes.successes, 0)
                    self.assertEqual(batch.metrics['task_scores'], (score,))
                    self.assertEqual(batch.metrics['timeout_case_ids'], ('simple.example',))
                    self.assertIsNone(record_from_episode(episode, train_case_ids=['simple.example'],
                                                         source_run_id='run', source_episode_id='episode'))

    def test_memory_is_separate_and_does_not_mutate_native_history(self):
        body = {"messages": [{"role": "system", "content": "native"},
                             {"role": "user", "content": "public task"}],
                "tools": [{"type": "function", "function": {"name": "api_fetch"}}]}
        memory = worker.memory_message("Use current observations.")
        injected = worker.inject_memory(body, memory)
        assert injected["messages"] == [body["messages"][0], memory, body["messages"][1]]
        injected["tools"][0]["function"]["name"] = "changed"
        assert body["tools"][0]["function"]["name"] == "api_fetch"
        assert len(body["messages"]) == 2
        assert worker.inject_memory(body, None) == body


    def test_runtime_preserves_native_score_for_budget_termination(self):
        with tempfile.TemporaryDirectory() as directory:
            self.check_truncated(Path(directory))

    def check_truncated(self, tmp_path):
        from memdist.benchmarks.automationbench.runtime import run_native_episode
        exchanges = tmp_path / "exchanges.jsonl"
        exchanges.write_text(json.dumps({"request": {"messages": []}, "response": {
            "choices": [{"message": {"role": "assistant", "content": "unfinished"},
                         "finish_reason": "length"}]}}) + "\n")
        episode = {"status": "completed", "task_id": "simple.example", "score": 0,
                   "success": False, "provider_exchanges_path": str(exchanges)}
        result = SimpleNamespace(returncode=0, stdout=json.dumps(episode), stderr="")
        with patch("memdist.benchmarks.automationbench.runtime.subprocess.run", return_value=result):
            returned = run_native_episode({"task_id": "simple.example"}, worker_command=["worker"])
        self.assertEqual(returned["score"], 0)
        self.assertFalse(returned["success"])
        self.assertEqual(returned["provider_exchanges"][0]["response"]["choices"][0]["finish_reason"], "length")


    def test_context_budget_requires_numeric_overflow_not_generic_schema_400(self):
        response = {"type": "BadRequestError", "message": "The input (132215 tokens) is longer than the model's context length (131072 tokens)."}
        self.assertEqual(worker.context_budget_details(400, response)["input_tokens"], 132215)
        self.assertIsNone(worker.context_budget_details(500, response))
        self.assertIsNone(worker.context_budget_details(400, {"type": "BadRequestError", "message": "Invalid context length parameter"}))
        self.assertIsNone(worker.context_budget_details(400, {"type": "BadRequestError", "message": "The input (120 tokens) is longer than the model's context length (131072 tokens)."}))

    def test_runtime_still_rejects_http_provider_faults(self):
        from memdist.benchmarks.automationbench.runtime import run_native_episode
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "provider.jsonl"
            path.write_text(json.dumps({"http_status": 400, "request": {},
                                        "response": {"message": "context overflow"}}) + "\n")
            episode = {"status": "completed", "task_id": "simple.example", "score": 0,
                       "success": False, "provider_exchanges_path": str(path)}
            result = SimpleNamespace(returncode=0, stdout=json.dumps(episode), stderr="")
            with patch("memdist.benchmarks.automationbench.runtime.subprocess.run", return_value=result):
                with self.assertRaisesRegex(RuntimeError, "provider exchange contains an error"):
                    run_native_episode({"task_id": "simple.example"}, worker_command=["worker"])

    def test_timeout_removes_only_the_container_created_by_that_call(self):
        from memdist.benchmarks.automationbench.runtime import run_native_episode
        completed = SimpleNamespace(returncode=0, stdout="", stderr="")
        with patch("memdist.benchmarks.automationbench.runtime.subprocess.run",
                   side_effect=[subprocess.TimeoutExpired("worker", 1), completed]) as run:
            with self.assertRaises(subprocess.TimeoutExpired):
                run_native_episode({"task_id": "simple.example"},
                                   worker_command=["/local/docker", "-H", "unix:///owned.sock",
                                                   "run", "--rm", "-i", "image", "worker"],
                                   timeout_s=1)
        launched = run.call_args_list[0].args[0]
        removed = run.call_args_list[1].args[0]
        name = launched[launched.index("--name") + 1]
        self.assertTrue(name.startswith("automationbench-native-"))
        self.assertEqual(removed, ["/local/docker", "-H", "unix:///owned.sock", "rm", "-f", name])

    def test_actor_thinking_is_explicit_and_sampling_budget_unchanged(self):
        settings = dict(thinking_enabled=True, temperature=.8, max_tokens=4096, seed=42)
        body = worker.actor_extra_body(settings)
        self.assertTrue(body["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(body["max_tokens"], 4096)
        self.assertEqual(body["temperature"], .8)
        self.assertFalse(worker.actor_extra_body({})["chat_template_kwargs"]["enable_thinking"])


class NativeWorkerProtocolTests(unittest.TestCase):
    def run_fixture_worker(self, *, fail=False):
        # A real child is required: contextlib/StringIO cannot reproduce process
        # exit handlers or writes to the original stdout file descriptor.
        code = f"""
import atexit, importlib.util, os, sys
spec = importlib.util.spec_from_file_location('fixture_worker', {str(ROOT / 'scripts/automationbench/native_worker.py')!r})
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
saved_stdout = sys.stdout
async def execute(request):
    print('upstream execution diagnostic')
    os.write(1, b'upstream fd diagnostic\\n')
    def report():
        print('ASSERTION ERROR SUMMARY')
        saved_stdout.write('caught failed rubric assertions\\n')
        saved_stdout.flush()
        os.write(1, b'upstream atexit fd diagnostic\\n')
    atexit.register(report)
    if {fail!r}:
        raise AssertionError('actual evaluator failure')
    return {{'tasks': [], 'score': 0.0, 'success': False}}
worker.execute = execute
worker.main()
"""
        return subprocess.run([sys.executable, "-c", code], input='{}',
                              capture_output=True, text=True, check=False)

    def test_protocol_stays_clean_through_atexit_and_fd_writes(self):
        result = self.run_fixture_worker()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {"tasks": [], "score": 0., "success": False})
        for diagnostic in ("upstream execution diagnostic", "upstream fd diagnostic",
                           "ASSERTION ERROR SUMMARY", "caught failed rubric assertions",
                           "upstream atexit fd diagnostic"):
            self.assertIn(diagnostic, result.stderr)
            self.assertNotIn(diagnostic, result.stdout)
        from memdist.benchmarks.automationbench.runtime import run_native_episode
        with patch("memdist.benchmarks.automationbench.runtime.subprocess.run", return_value=result):
            response = run_native_episode({"operation": "describe"}, worker_command=["worker"])
        self.assertFalse(response["success"])
        self.assertEqual(response["score"], 0.)

    def test_actual_exception_stays_nonzero_and_has_no_protocol_result(self):
        result = self.run_fixture_worker(fail=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("AssertionError: actual evaluator failure", result.stderr)
        self.assertIn("ASSERTION ERROR SUMMARY", result.stderr)
        from memdist.benchmarks.automationbench.runtime import run_native_episode
        with patch("memdist.benchmarks.automationbench.runtime.subprocess.run", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "exited 1"):
                run_native_episode({"operation": "describe"}, worker_command=["worker"])

    def test_caller_still_rejects_extra_stdout_content(self):
        from memdist.benchmarks.automationbench.runtime import run_native_episode
        result = SimpleNamespace(returncode=0, stdout='{"tasks": []}\nunexpected output', stderr="")
        with patch("memdist.benchmarks.automationbench.runtime.subprocess.run", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "one JSON response"):
                run_native_episode({"operation": "describe"}, worker_command=["worker"])


if __name__ == "__main__":
    unittest.main()
