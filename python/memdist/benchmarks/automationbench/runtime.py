"""JSON subprocess bridge to official AutomationBench's Python 3.13 worker."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping, Sequence
from uuid import uuid4


def captured_memory_message(output: Path) -> dict[str, str] | None:
    """Read the exact injected message, including for older timeout records."""
    first_request = output / "provider-0001-request.json"
    if not first_request.is_file():
        return None
    messages = json.loads(first_request.read_text())["messages"]
    injected = [message for message in messages
                if message.get("role") == "system"
                and "<automationbench_retrieved_memory>" in str(message.get("content", ""))]
    if len(injected) > 1:
        raise ValueError("Timeout provider request contains ambiguous Memory injection")
    return injected[0] if injected else None


def timed_out_episode(request: Mapping[str, Any], timeout_s: float, *,
                      request_errors: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Keep the last completed environment score, excluding all training data."""
    output = Path(request["output_dir"])
    progress_path = output / "timeout-progress.json"
    # A missing snapshot means environment setup never finished. Do not invent
    # a benchmark score for a broken worker/container startup.
    progress = json.loads(progress_path.read_text())
    if progress["task_id"] != request["task_id"]:
        raise ValueError("Timeout progress belongs to a different task")
    errors = progress if request_errors is None else request_errors
    # Once a trajectory times out, earlier request errors
    # belong to this discarded trajectory. Preserve their evidence without
    # promoting one timed-out task into a campaign-wide failure.
    episode = {
        "status": "completed", "task_id": request["task_id"],
        "score": float(progress["score"]), "success": False,
        "messages": [], "trajectory": [], "provider_exchanges": [],
        "provider_exchanges_path": str(output / "provider-exchanges.jsonl"),
        "native_result_path": str(progress_path),
        "steps": progress["steps"], "model": request.get("model"),
        "seed": request.get("seed"), "temperature": request.get("temperature"),
        "purpose": request.get("purpose"), "benchmark_version": "1.0.6",
        "injected_memory_message": captured_memory_message(output) or request.get("injected_memory_message"),
        "budget_stop_reason": "wall_clock_timeout" if request_errors is None else "request_timeout",
        "termination_status": "TLE",
        "discard_trajectory": True,
        "timeout_seconds": timeout_s, "partial_score_saved_at": progress["saved_at"],
        "auxiliary_calls": [],
        "provider_errors": errors.get("provider_errors", []),
        "auxiliary_errors": errors.get("auxiliary_errors", []),
    }
    if not 0 <= episode["score"] <= 1:
        raise ValueError("Timeout progress score is out of range")
    (output / "timeout-episode.json").write_text(json.dumps(episode, indent=2))
    return episode


def recover_worker_timeout(request: Mapping[str, Any], timeout_s: float, *,
                           returncode: int, stderr: str) -> dict[str, Any]:
    """Recover a reported request timeout for one native episode, or raise the worker error."""
    status_path = Path(request.get("output_dir", "")) / "worker-status.json"
    if returncode == 1 and request.get("operation") == "run" and status_path.is_file():
        status = json.loads(status_path.read_text())
        error_types = [str(error).split(":", 1)[0]
                       for error in status.get("provider_errors", [])]
        error_types.extend(error.get("error_type") for error in status.get("auxiliary_errors", []))
        timeout_types = {"APITimeoutError", "ReadTimeout", "WriteTimeout",
                         "ConnectTimeout", "PoolTimeout", "TimeoutException", "TimeoutError"}
        # Native atexit summaries may follow the actual traceback.
        reported_failure = [
            line for line in stderr.splitlines()
            if re.match(r"^(?:[\w.]+(?:Error|Exception)|KeyboardInterrupt|SystemExit)(?::|$)", line)
        ][-1:]
        timeout_failure = reported_failure in [
            ["RuntimeError: Native auxiliary generation failed; inspect auxiliary metadata"],
            ["RuntimeError: Native episode encountered provider errors; inspect worker-status.json"],
        ]
        if timeout_failure and error_types and all(kind in timeout_types for kind in error_types):
            return timed_out_episode(request, timeout_s, request_errors=status)
    raise RuntimeError(f"AutomationBench native worker exited {returncode} for {request.get('task_id')}: "
                       + stderr[-16000:])


def run_native_episode(request: Mapping[str, Any], *, worker_command: Sequence[str],
                       timeout_s: float = 1200) -> dict[str, Any]:
    """Execute one worker operation; provider/evaluator failures raise explicitly.

    Docker workers must mount local output paths at their identical absolute host
    paths. ``worker_command`` must preserve stdin (Docker's ``-i`` option).
    """
    command = list(worker_command)
    cleanup_command = None
    if command and Path(command[0]).name == "docker" and "run" in command:
        index = command.index("run")
        if any(arg == "--name" or arg.startswith("--name=") for arg in command[index + 1:]):
            raise ValueError("Native worker Docker command must leave container naming to the runtime")
        container_name = "automationbench-native-" + uuid4().hex
        command[index + 1:index + 1] = ["--name", container_name]
        cleanup_command = command[:index] + ["rm", "-f", container_name]
    try:
        process = subprocess.run(command, input=json.dumps(dict(request)),
                                 capture_output=True, text=True, timeout=timeout_s)
    except BaseException as error:
        if cleanup_command is not None:
            # subprocess.run kills the Docker CLI on timeout; its container can
            # survive. Remove only the unique container created by this call.
            subprocess.run(cleanup_command, capture_output=True, text=True, timeout=30)
        if isinstance(error, subprocess.TimeoutExpired) and request.get("operation") == "run":
            return timed_out_episode(request, timeout_s)
        raise
    if process.returncode:
        return recover_worker_timeout(request, timeout_s, returncode=process.returncode,
                                      stderr=process.stderr)
    try:
        episode = json.loads(process.stdout)
    except (TypeError, json.JSONDecodeError) as error:
        raise RuntimeError("Native worker did not return one JSON response: "
                           + process.stdout[-2000:]) from error
    if request.get("operation") == "describe":
        return episode
    if episode.get("status") != "completed":
        raise RuntimeError(f"Native episode did not complete: {episode}")
    if episode.get("task_id") != request["task_id"]:
        raise RuntimeError("Native worker returned a different task")
    score = float(episode["score"])
    if not 0 <= score <= 1:
        raise ValueError(f"Native task score out of range: {score}")
    # Parent consumers receive only observable requests/responses; the native
    # export with assertions and end state is never loaded into this bridge.
    path = Path(episode["provider_exchanges_path"])
    exchanges = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not exchanges:
        raise RuntimeError("Native episode contains no captured provider exchanges")
    for item in exchanges:
        verified_budget = (
            episode.get("budget_stop_reason") == "context_budget"
            and item.get("error_kind") == "context_budget"
            and item.get("http_status") == 400
        )
        if item.get("error") or (item.get("http_status", 200) >= 400 and not verified_budget):
            raise RuntimeError("Native provider exchange contains an error")
    episode["provider_exchanges"] = exchanges
    return episode


@dataclass
class NativeAutomationBenchRuntime:
    worker_command: Sequence[str]
    output_root: str | Path
    source: str | Path
    base_url: str
    model: str
    max_steps: int = 50
    temperature: float = 0
    seed: int = 42
    timeout_s: float = 1200
    api_key: str = field(default="automationbench-local-worker", repr=False)
    max_tokens: int = 4096
    extra_request: Mapping[str, Any] = field(default_factory=dict)

    def describe(self, task_ids: Sequence[str]) -> list[dict[str, Any]]:
        result = run_native_episode({"operation": "describe", "source": str(self.source),
                                     "task_ids": list(task_ids)},
                                    worker_command=self.worker_command, timeout_s=self.timeout_s)
        return result["tasks"]

    def run(self, task_id: str, memory_text: str | None = None, *,
            injected_memory_message: dict[str, str] | None = None,
            model: str | None = None, base_url: str | None = None,
            seed: int | None = None, temperature: float | None = None,
            purpose: str | None = None, api_key: str | None = None,
            max_tokens: int | None = None) -> dict[str, Any]:
        # A fresh process and fresh output directory create a fresh native WorldState.
        request = dict(self.extra_request)
        request.update(operation="run", task_id=task_id, source=str(self.source),
                       base_url=base_url or self.base_url, model=model or self.model,
                       output_dir=str(Path(self.output_root) / uuid4().hex),
                       memory_text=memory_text, injected_memory_message=injected_memory_message,
                       max_steps=self.max_steps, max_tokens=self.max_tokens if max_tokens is None else max_tokens,
                       api_key=self.api_key if api_key is None else api_key,
                       temperature=self.temperature if temperature is None else temperature,
                       seed=self.seed if seed is None else seed, purpose=purpose)
        return run_native_episode(request, worker_command=self.worker_command, timeout_s=self.timeout_s)
