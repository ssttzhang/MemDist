"""SGLang services owned by one MemDist run; never stop unrelated processes."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import suppress
from pathlib import Path

from memdist.config import RunConfig


class GPUNotIdleError(RuntimeError):
    """A visible device still has CUDA allocations or a compute process."""


def require_idle_gpus(gpus: list[int]) -> None:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    )
    devices = {
        int(index): (uuid.strip(), int(memory))
        for index, uuid, memory in (
            line.split(",") for line in result.stdout.splitlines() if line.strip()
        )
    }
    for gpu in gpus:
        if gpu not in devices:
            raise RuntimeError(f"GPU {gpu} is not visible to nvidia-smi")
        if devices[gpu][1] > 1024:
            raise GPUNotIdleError(f"GPU {gpu} already uses {devices[gpu][1]} MiB; choose idle GPUs")
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    )
    selected = {devices[gpu][0]: gpu for gpu in gpus}
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        uuid, pid = (value.strip() for value in line.split(","))
        if uuid in selected:
            raise GPUNotIdleError(
                f"GPU {selected[uuid]} has an existing compute process (PID {pid}); "
                "choose idle GPUs"
            )


def process_identity(pid: int) -> str | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None if fields[0] == "Z" else fields[19]


def _live_process_groups(groups: set[int]) -> set[int]:
    """Observe non-zombie members, even when their service leader has exited."""
    live: set[int] = set()
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        try:
            fields = (process / "stat").read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        group = int(fields[2])
        if fields[0] != "Z" and group in groups:
            live.add(group)
    return live


def _wait_process_groups(groups: set[int], *, timeout: float = 30) -> set[int]:
    deadline = time.monotonic() + timeout
    while remaining := _live_process_groups(groups):
        if time.monotonic() >= deadline:
            return remaining
        time.sleep(0.25)
    return set()


def _wait_idle_gpus(gpus: list[int], *, timeout: float = 30) -> None:
    """Allow asynchronous CUDA teardown; never signal a GPU-reported PID."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            require_idle_gpus(gpus)
            return
        except GPUNotIdleError as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"GPUs did not become idle after stopping this pool: {exc}"
                ) from exc
            time.sleep(0.25)


def service_commands(config: RunConfig, model: Path) -> list[dict[str, object]]:
    """Keep the original policy and embedding semantics, with configurable hardware."""
    runtime = config.runtime
    credentials = config.runtime_dir / "credentials"
    policy_key = (credentials / "qwen-vllm.key").read_text().strip()
    embedding_key = (credentials / "qwen-embedding-local.key").read_text().strip()
    deterministic_policy_args = (
        ["--enable-deterministic-inference", "--sampling-backend", "pytorch"]
        if runtime.policy_deterministic_inference
        else []
    )
    policy_seed_args = (
        ["--random-seed", str(runtime.policy_random_seed)]
        if runtime.policy_random_seed is not None
        else []
    )
    services: list[dict[str, object]] = []
    for index, gpu_group in enumerate(runtime.policy_gpu_groups):
        port = runtime.policy_base_port + index
        services.append(
            {
                "name": f"policy-{index}",
                "gpus": list(gpu_group),
                "port": port,
                "cwd": str(model.parent),
                "key": policy_key,
                "command": [
                    runtime.python,
                    "-m",
                    "sglang.launch_server",
                    "--model-path",
                    str(model),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--served-model-name",
                    config.policy_model_id,
                    "--tp-size",
                    str(runtime.policy_tensor_parallel_size),
                    "--nccl-port",
                    str(runtime.nccl_base_port + index),
                    "--context-length",
                    str(
                        config.automationbench.context_length
                        if config.automationbench is not None
                        else 65536 if config.benchmark == "scienceworld"
                        else 32768
                    ),
                    "--mem-fraction-static",
                    str(runtime.policy_memory_fraction),
                    "--dtype",
                    "bfloat16",
                    "--trust-remote-code",
                    "--mamba-scheduler-strategy",
                    "no_buffer" if runtime.policy_disable_radix_cache else "extra_buffer",
                    *(["--disable-radix-cache"] if runtime.policy_disable_radix_cache else []),
                    *(
                        ["--max-running-requests", str(runtime.policy_max_running_requests)]
                        if runtime.policy_max_running_requests is not None
                        else []
                    ),
                    *deterministic_policy_args,
                    *policy_seed_args,
                    f"--api-key={policy_key}",
                    *(["--tool-call-parser", "qwen3_coder"] if config.automationbench else []),
                    *(["--chat-template", str(config.automationbench.chat_template)] if config.automationbench else []),
                ],
            }
        )
    # This relative model path is deliberate: SGLang 0.5.10 exposes it as the
    # embedding identity. Moving the directory does not change that identity.
    services.append(
        {
            "name": "embedding",
            "gpus": [runtime.gpus[-1]],
            "port": runtime.embedding_port,
            "cwd": str(config.embedding_model.parent),
            "key": embedding_key,
            "command": [
                runtime.python,
                "-m",
                "sglang.launch_server",
                "--model-path",
                config.embedding_model.name,
                "--host",
                "127.0.0.1",
                "--port",
                str(runtime.embedding_port),
                "--served-model-name",
                config.embedding_model.name,
                "--tp-size",
                "1",
                "--nccl-port",
                str(runtime.nccl_base_port + runtime.policy_replica_count),
                "--context-length",
                "8192",
                "--mem-fraction-static",
                str(runtime.embedding_memory_fraction),
                "--dtype",
                "bfloat16",
                "--trust-remote-code",
                "--is-embedding",
                "--disable-radix-cache",
                "--chunked-prefill-size",
                "-1",
                f"--api-key={embedding_key}",
            ],
        }
    )
    return services


def _save(path: Path, processes: list[dict[str, object]]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(processes, indent=2) + "\n")
    temporary.replace(path)


def stop(config: RunConfig) -> None:
    state = config.runtime_dir / "pool.json"
    if not state.exists():
        return
    processes = json.loads(state.read_text())
    owned = [
        item for item in processes if process_identity(int(item["pid"])) == item["start_ticks"]
    ]
    # A missing leader can leave children from an earlier stop. Observe that
    # group, but never signal it without the recorded leader's identity.
    groups = {
        int(item["pid"])
        for item in processes
        if process_identity(int(item["pid"])) in (None, item["start_ticks"])
    }
    for item in owned:
        if process_identity(int(item["pid"])) == item["start_ticks"]:
            with suppress(ProcessLookupError):
                os.killpg(int(item["pid"]), signal.SIGTERM)
    remaining = _wait_process_groups(groups) if groups else set()
    for item in owned:
        if (
            int(item["pid"]) in remaining
            and process_identity(int(item["pid"])) == item["start_ticks"]
        ):
            with suppress(ProcessLookupError):
                os.killpg(int(item["pid"]), signal.SIGKILL)
    if remaining:
        remaining = _wait_process_groups(remaining)
        if remaining:
            raise TimeoutError(f"SGLang process groups did not exit: {sorted(remaining)}")
    if groups:
        _wait_idle_gpus(config.runtime.gpus)
    state.unlink()


def start(config: RunConfig, model: Path) -> None:
    state = config.runtime_dir / "pool.json"
    if state.exists():
        raise RuntimeError(
            f"A pool state already exists; run memdist stop for this config: {state}"
        )
    require_idle_gpus(config.runtime.gpus)
    model_config = json.loads((model / "config.json").read_text())
    if model_config.get("model_type") in {"qwen3_5_text", "qwen3_5_moe_text"}:
        from memdist.runtime.deployment_export import export_sglang_checkpoint

        deployed = model.with_name("checkpoint-sglang")
        export_sglang_checkpoint(
            source_checkpoint=model,
            base_checkpoint=config.model,
            output_dir=deployed,
        )
        model = deployed
    services = service_commands(config, model)
    logs = config.runtime_dir / "logs"
    logs.mkdir(exist_ok=True)
    processes: list[dict[str, object]] = []
    service_environment = (
        config.automationbench.resolved_runtime_options()["services"]
        if config.automationbench is not None else {}
    )

    def launch(service: dict[str, object]) -> None:
        environment = {
            **os.environ,
            **service_environment,
            "CUDA_VISIBLE_DEVICES": ",".join(map(str, service["gpus"])),
        }
        with (logs / f"{service['name']}.log").open("a") as log:
            process = subprocess.Popen(
                service["command"],
                cwd=service["cwd"],
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        identity = process_identity(process.pid)
        if identity is None:
            raise RuntimeError(f"{service['name']} exited during startup; see {logs}")
        processes.append(
            {
                "name": service["name"],
                "pid": process.pid,
                "start_ticks": identity,
                "model": str(model),
                "gpus": service["gpus"],
            }
        )
        _save(state, processes)

    def wait_until_ready(pending: list[dict[str, object]]) -> None:
        deadline = time.monotonic() + config.runtime.startup_timeout_seconds
        while pending:
            if any(
                process_identity(int(item["pid"])) != item["start_ticks"]
                for item in processes
            ):
                raise RuntimeError(f"An SGLang service exited; inspect {logs}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"SGLang startup timed out; inspect {logs}")
            for service in pending[:]:
                request = urllib.request.Request(
                    f"http://127.0.0.1:{service['port']}/health",
                    headers={"Authorization": f"Bearer {service['key']}"},
                )
                try:
                    with urllib.request.urlopen(request, timeout=2) as response:
                        if response.status == 200:
                            pending.remove(service)
                except (urllib.error.URLError, TimeoutError):
                    pass
            if pending:
                time.sleep(1)

    try:
        policy_services = services[:-1]
        for service in policy_services:
            launch(service)
        wait_until_ready(list(policy_services))
        for service in policy_services:
            request = urllib.request.Request(
                f"http://127.0.0.1:{service['port']}/v1/tokenize",
                data=json.dumps(
                    {"model": config.policy_model_id, "prompt": "MemDist tokenizer probe"}
                ).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {service['key']}",
                },
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                value = json.load(response)
            count = value.get("count") if isinstance(value, dict) else None
            tokens = value.get("tokens") if isinstance(value, dict) else None
            if (
                not isinstance(count, int)
                or not isinstance(tokens, list)
                or count != len(tokens)
            ):
                raise RuntimeError(
                    f"policy tokenizer probe returned malformed data: {service['name']}"
                )

        # The embedding server shares the final GPU.  Starting it only after
        # every policy replica is ready preserves parallel TP1 startup while
        # preventing a colocated process from skewing TP rank memory checks.
        embedding_service = services[-1]
        launch(embedding_service)
        wait_until_ready([embedding_service])
    except BaseException:
        stop(config)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("start", "stop"))
    args = parser.parse_args()
    config = RunConfig.model_validate_json(Path(os.environ["MEMDIST_RUNTIME_CONFIG"]).read_text())
    if args.mode == "stop":
        stop(config)
    else:
        start(config, Path(os.environ["MEMDIST_MODEL_PATH"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
