"""CPU-only verification of the machine boundary; no GPU process is launched."""

import errno
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from memdist.cli import campaign_arguments, main
from memdist.config import AutomationBenchConfig, RunConfig, RuntimeConfig, load_config
from memdist.runtime import pool
from memdist.runtime.registry import prepare_runtime, resource_registry
from memdist.runtime.train import training_command


def configuration(tmp_path: Path) -> RunConfig:
    return RunConfig(
        benchmark="alfworld",
        model=tmp_path / "model",
        embedding_model=tmp_path / "embedding",
        data_root=tmp_path / "data",
        output_dir=tmp_path / "run",
        runtime=RuntimeConfig(gpus=[2, 3], episode_batch_size=16),
    )


def test_registry_loads_in_bundled_memrl(tmp_path):
    from memrl.experiment.resources import load_resource_registry

    config = configuration(tmp_path)
    path = prepare_runtime(config)
    assert path.is_file()
    load_resource_registry(config.runtime_dir / "resources.json")
    registry = resource_registry(config)
    assert len(registry["deployments"]) == 2
    assert registry["embeddings"]["qwen_embedding_v1"]["dimension"] == 1024
    assert (config.runtime_dir / "credentials/qwen-vllm.key").stat().st_mode & 0o777 == 0o600


def test_policy_embedding_commands_use_configured_hardware(tmp_path):
    config = configuration(tmp_path)
    prepare_runtime(config)
    services = pool.service_commands(config, config.model)
    assert [service["gpus"] for service in services] == [[2], [3], [3]]
    assert len({service["port"] for service in services}) == 3
    nccl_ports = [
        int(service["command"][service["command"].index("--nccl-port") + 1])
        for service in services
    ]
    assert nccl_ports == [18135, 18136, 18137]
    assert len(set(nccl_ports)) == len(services)
    embedding = services[-1]
    command = embedding["command"]
    assert command[command.index("--model-path") + 1] == "embedding"
    assert embedding["cwd"] == str(tmp_path)
    assert "--pooling-method" not in command
    assert "--is-embedding" in command
    assert "--prefill-only-disable-kv-cache" not in command
    assert "--language-model-only" not in services[0]["command"]
    assert "--language-only" not in services[0]["command"]


def test_service_api_keys_are_safe_when_the_secret_starts_with_a_dash(tmp_path):
    config = configuration(tmp_path)
    prepare_runtime(config)
    credentials = config.runtime_dir / "credentials"
    (credentials / "qwen-vllm.key").write_text("-policy-secret\n")
    (credentials / "qwen-embedding-local.key").write_text("-embedding-secret\n")

    services = pool.service_commands(config, config.model)

    assert "--api-key=-policy-secret" in services[0]["command"]
    assert "--api-key=-embedding-secret" in services[-1]["command"]


def test_tensor_parallel_policy_uses_one_replica_and_all_configured_gpus(tmp_path):
    config = RunConfig(
        benchmark="alfworld",
        model=tmp_path / "Qwen3.5-27B",
        embedding_model=tmp_path / "embedding",
        data_root=tmp_path / "data",
        output_dir=tmp_path / "run",
        runtime=RuntimeConfig(
            gpus=list(range(8)),
            policy_tensor_parallel_size=8,
            episode_batch_size=8,
        ),
    )
    prepare_runtime(config)

    services = pool.service_commands(config, config.model)

    assert len(services) == 2
    assert services[0]["gpus"] == list(range(8))
    assert services[0]["command"][services[0]["command"].index("--tp-size") + 1] == "8"
    assert services[0]["command"][
        services[0]["command"].index("--served-model-name") + 1
    ] == "Qwen3.5-27B"
    assert services[1]["gpus"] == [7]


def test_tensor_parallel_layout_must_divide_configured_gpus():
    with pytest.raises(ValueError, match="divide evenly"):
        RuntimeConfig(gpus=list(range(8)), policy_tensor_parallel_size=3)


@pytest.mark.parametrize("paper_runtime", [None, "9b", "27b", "35b-a3b"])
def test_embedding_starts_only_after_parallel_policy_services_are_ready(
    tmp_path, monkeypatch, paper_runtime
):
    config = configuration(tmp_path)
    first_switch = "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM"
    second_switch = "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT"
    monkeypatch.delenv(first_switch, raising=False)
    monkeypatch.delenv(second_switch, raising=False)
    if paper_runtime is not None:
        config = config.model_copy(update={
            "benchmark": "automationbench",
            "automationbench": AutomationBenchConfig(
                paper_runtime=paper_runtime, chat_template=tmp_path / "template.jinja",
                split_manifest=tmp_path / "split.json", worker_command=["worker"],
            ),
        })
    if paper_runtime == "27b":
        monkeypatch.setenv(first_switch, "1")
    config.model.mkdir()
    (config.model / "config.json").write_text("{}")
    prepare_runtime(config)
    services = [
        {
            "name": name,
            "gpus": [gpu],
            "port": port,
            "cwd": str(tmp_path),
            "key": "secret",
            "command": ["service", name],
        }
        for name, gpu, port in (
            ("policy-0", 2, 18035),
            ("policy-1", 3, 18036),
            ("embedding", 3, 18031),
        )
    ]
    launched: list[str] = []
    healthy: list[str] = []

    class Process:
        def __init__(self, command, **kwargs):  # type: ignore[no-untyped-def]
            environment = kwargs["env"]
            if paper_runtime == "27b":
                assert environment[first_switch] == "1"
                assert environment[second_switch] == "0"
            else:
                assert first_switch not in environment
                assert second_switch not in environment
            launched.append(command[-1])
            if command[-1] == "embedding":
                assert healthy == ["policy-0", "policy-1"]
            self.pid = 100 + len(launched)

    class Response:
        status = 200

        def __init__(self, body: bytes = b"") -> None:
            self.body = body

        def __enter__(self):  # type: ignore[no-untyped-def]
            return self

        def __exit__(self, *args):  # type: ignore[no-untyped-def]
            return None

        def read(self, *args):  # type: ignore[no-untyped-def]
            del args
            return self.body

    def urlopen(request, timeout):  # type: ignore[no-untyped-def]
        del timeout
        name = next(item["name"] for item in services if str(item["port"]) in request.full_url)
        if request.full_url.endswith("/v1/tokenize"):
            return Response(json.dumps({"count": 1, "tokens": [1]}).encode())
        healthy.append(name)
        return Response()

    monkeypatch.setattr(pool, "require_idle_gpus", lambda gpus: None)
    monkeypatch.setattr(pool, "service_commands", lambda config, model: services)
    monkeypatch.setattr(pool.subprocess, "Popen", Process)
    monkeypatch.setattr(pool, "process_identity", lambda pid: f"identity-{pid}")
    monkeypatch.setattr(pool.urllib.request, "urlopen", urlopen)

    pool.start(config, config.model)

    assert launched == ["policy-0", "policy-1", "embedding"]
    assert healthy == ["policy-0", "policy-1", "embedding"]
    assert second_switch not in pool.os.environ


def test_stop_does_not_signal_reused_pid(tmp_path, monkeypatch):
    config = configuration(tmp_path)
    prepare_runtime(config)
    state = config.runtime_dir / "pool.json"
    state.write_text(json.dumps([{"pid": 123, "start_ticks": "old", "name": "policy"}]))
    monkeypatch.setattr(pool, "process_identity", lambda pid: "new")
    signal_process = Mock()
    monkeypatch.setattr(pool.os, "killpg", signal_process)
    pool.stop(config)
    signal_process.assert_not_called()
    assert not state.exists()


@pytest.mark.parametrize("error", [FileNotFoundError(), ProcessLookupError()])
def test_process_identity_treats_disappearing_proc_entry_as_exited(monkeypatch, error):
    def read_stat(path, *args, **kwargs):
        assert path == Path("/proc/123/stat")
        raise error

    monkeypatch.setattr(Path, "read_text", read_stat)
    assert pool.process_identity(123) is None


@pytest.mark.parametrize("error", [PermissionError(), OSError(errno.EIO, "I/O failure")])
def test_process_identity_does_not_hide_other_proc_errors(monkeypatch, error):
    def read_stat(path, *args, **kwargs):
        raise error

    monkeypatch.setattr(Path, "read_text", read_stat)
    with pytest.raises(type(error)):
        pool.process_identity(123)


def test_stop_handles_proc_entry_disappearing_after_term(tmp_path, monkeypatch):
    config = configuration(tmp_path)
    prepare_runtime(config)
    state = config.runtime_dir / "pool.json"
    state.write_text(json.dumps([{"pid": 123, "start_ticks": "owned", "name": "policy"}]))
    read_text = Path.read_text
    exited = False

    def read_stat(path, *args, **kwargs):
        if path != Path("/proc/123/stat"):
            return read_text(path, *args, **kwargs)
        if exited:
            raise ProcessLookupError(errno.ESRCH, "No such process")
        return "123 (policy) " + " ".join(["S", *(["0"] * 18), "owned"])

    signals = []

    def terminate(pid, signal):
        nonlocal exited
        signals.append((pid, signal))
        exited = True

    monkeypatch.setattr(Path, "read_text", read_stat)
    monkeypatch.setattr(pool.os, "killpg", terminate)
    monkeypatch.setattr(pool, "_wait_process_groups", lambda groups: set())
    monkeypatch.setattr(pool, "_wait_idle_gpus", lambda gpus: None)
    pool.stop(config)
    assert signals == [(123, pool.signal.SIGTERM)]
    assert not state.exists()


def test_stop_signals_only_recorded_process_group(tmp_path, monkeypatch):
    config = configuration(tmp_path)
    prepare_runtime(config)
    state = config.runtime_dir / "pool.json"
    state.write_text(json.dumps([{"pid": 123, "start_ticks": "owned", "name": "policy"}]))
    identity = {123: "owned"}
    monkeypatch.setattr(pool, "process_identity", lambda pid: identity.get(pid))
    calls = []

    def terminate(pid, signal):
        calls.append(pid)
        identity.pop(pid)

    monkeypatch.setattr(pool.os, "killpg", terminate)
    monkeypatch.setattr(pool, "_wait_process_groups", lambda groups: set())
    monkeypatch.setattr(pool, "_wait_idle_gpus", lambda gpus: None)
    pool.stop(config)
    assert calls == [123]


def test_stop_waits_for_children_after_leader_exits(tmp_path, monkeypatch):
    config = configuration(tmp_path)
    prepare_runtime(config)
    state = config.runtime_dir / "pool.json"
    state.write_text(json.dumps([{"pid": 123, "start_ticks": "owned"}]))
    identities = {123: "owned"}
    events = []
    samples = iter([{123}, set()])

    def terminate(pid, sig):
        assert (pid, sig) == (123, pool.signal.SIGTERM)
        events.append("term")
        identities.pop(pid)

    def members(groups):
        assert groups == {123}
        assert state.exists()
        events.append("members")
        return next(samples)

    def idle(gpus):
        assert gpus == [2, 3]
        assert state.exists()
        events.append("idle")

    monkeypatch.setattr(pool, "process_identity", identities.get)
    monkeypatch.setattr(pool.os, "killpg", terminate)
    monkeypatch.setattr(pool, "_live_process_groups", members)
    monkeypatch.setattr(pool.time, "sleep", lambda seconds: events.append("wait"))
    monkeypatch.setattr(pool, "_wait_idle_gpus", idle)

    pool.stop(config)

    assert events == ["term", "members", "wait", "members", "idle"]
    assert not state.exists()


def test_stop_waits_after_kill_before_removing_state(tmp_path, monkeypatch):
    config = configuration(tmp_path)
    prepare_runtime(config)
    state = config.runtime_dir / "pool.json"
    state.write_text(json.dumps([{"pid": 123, "start_ticks": "owned"}]))
    events = []
    waits = iter([{123}, set()])

    def wait(groups):
        assert state.exists()
        events.append("wait")
        return next(waits)

    monkeypatch.setattr(pool, "process_identity", lambda pid: "owned")
    monkeypatch.setattr(pool.os, "killpg", lambda pid, sig: events.append(sig.name))
    monkeypatch.setattr(pool, "_wait_process_groups", wait)
    monkeypatch.setattr(pool, "_wait_idle_gpus", lambda gpus: events.append("idle"))

    pool.stop(config)

    assert events == ["SIGTERM", "wait", "SIGKILL", "wait", "idle"]
    assert not state.exists()


@pytest.mark.parametrize("next_identity", [None, "reused"])
def test_stop_does_not_kill_unverifiable_group_and_keeps_state(
    tmp_path, monkeypatch, next_identity
):
    config = configuration(tmp_path)
    prepare_runtime(config)
    state = config.runtime_dir / "pool.json"
    original = json.dumps([{"pid": 123, "start_ticks": "owned"}])
    state.write_text(original)
    identities = {123: "owned"}
    signals = []

    def terminate(pid, sig):
        signals.append(sig)
        identities[pid] = next_identity

    monkeypatch.setattr(pool, "process_identity", identities.get)
    monkeypatch.setattr(pool.os, "killpg", terminate)
    monkeypatch.setattr(pool, "_wait_process_groups", lambda groups: groups)

    with pytest.raises(TimeoutError, match="process groups did not exit"):
        pool.stop(config)

    assert signals == [pool.signal.SIGTERM]
    assert state.read_text() == original


def test_stop_rechecks_gpu_release_when_leader_already_missing(tmp_path, monkeypatch):
    config = configuration(tmp_path)
    prepare_runtime(config)
    state = config.runtime_dir / "pool.json"
    original = json.dumps([{"pid": 123, "start_ticks": "owned"}])
    state.write_text(original)
    signal_process = Mock()
    monkeypatch.setattr(pool, "process_identity", lambda pid: None)
    monkeypatch.setattr(pool.os, "killpg", signal_process)
    monkeypatch.setattr(pool, "_wait_process_groups", lambda groups: set())
    monkeypatch.setattr(
        pool, "_wait_idle_gpus", Mock(side_effect=TimeoutError("still releasing CUDA"))
    )

    with pytest.raises(TimeoutError, match="still releasing CUDA"):
        pool.stop(config)

    signal_process.assert_not_called()
    assert state.read_text() == original


def test_live_groups_finds_children_without_leader_and_ignores_zombies(monkeypatch):
    paths = [Path(f"/proc/{name}") for name in ("self", "200", "201", "202", "203")]
    contents = {
        "200": "200 (service child) S 1 123 123",
        "201": "201 (unrelated) S 1 999 999",
        "202": "202 (exited child) Z 1 124 124",
    }

    def read(path):
        if path.parent.name == "203":
            raise ProcessLookupError(errno.ESRCH, "process exited")
        return contents[path.parent.name]

    monkeypatch.setattr(Path, "iterdir", lambda path: iter(paths))
    monkeypatch.setattr(Path, "read_text", read)

    assert pool._live_process_groups({123, 124}) == {123}


def test_live_groups_does_not_hide_permission_errors(monkeypatch):
    monkeypatch.setattr(Path, "iterdir", lambda path: iter([Path("/proc/200")]))
    monkeypatch.setattr(Path, "read_text", Mock(side_effect=PermissionError("denied")))
    with pytest.raises(PermissionError, match="denied"):
        pool._live_process_groups({123})


def test_wait_process_groups_is_bounded(monkeypatch):
    clock = iter([0.0, 0.1, 1.0])
    monkeypatch.setattr(pool.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(pool.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(pool, "_live_process_groups", lambda groups: {123})
    assert pool._wait_process_groups({123}, timeout=1) == {123}


def test_wait_idle_gpus_allows_asynchronous_cuda_release(monkeypatch):
    check = Mock(side_effect=[pool.GPUNotIdleError("still allocated"), None])
    sleep = Mock()
    monkeypatch.setattr(pool, "require_idle_gpus", check)
    monkeypatch.setattr(pool.time, "sleep", sleep)

    pool._wait_idle_gpus([2, 3])

    assert check.call_count == 2
    sleep.assert_called_once_with(0.25)


def test_wait_idle_gpus_busy_timeout_is_bounded(monkeypatch):
    clock = iter([0.0, 1.0])
    monkeypatch.setattr(pool.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(
        pool, "require_idle_gpus", Mock(side_effect=pool.GPUNotIdleError("busy"))
    )
    with pytest.raises(TimeoutError, match="GPUs did not become idle"):
        pool._wait_idle_gpus([2, 3], timeout=1)


@pytest.mark.parametrize("error", [RuntimeError("missing GPU"), PermissionError("denied")])
def test_wait_idle_gpus_does_not_retry_unknown_failures(monkeypatch, error):
    check = Mock(side_effect=error)
    monkeypatch.setattr(pool, "require_idle_gpus", check)
    with pytest.raises(type(error), match=str(error)):
        pool._wait_idle_gpus([2, 3])
    check.assert_called_once_with([2, 3])


def test_training_launcher_has_no_host_paths_or_score_weighting():
    command = training_command(
        {
            "MODEL_PATH": "/models/policy",
            "TRAIN_DATA": "/runs/data.jsonl",
            "OUTPUT_DIR": "/runs/sft",
            "MAX_STEPS": "4",
            "TRAINING_EPOCHS": "2",
            "START_EPOCH": "5",
            "SFT_GPUS": "2,3",
            "MASTER_PORT": "29900",
            "SFT_CAUSAL_CONV_BACKEND": "torch",
            "RESUME_TRAINING_STATE": "/runs/previous-state",
        }
    )
    assert "--nproc-per-node=2" in command
    assert "--master-port=29900" in command
    assert command[command.index("--start-epoch") + 1] == "5"
    assert command[command.index("--global-total-epochs") + 1] == "11"
    assert command[command.index("--causal-conv-backend") + 1] == "torch"
    assert command[command.index("--resume-training-state") + 1] == "/runs/previous-state"
    # argv[0] is the caller-selected Python executable and may live in a user
    # virtualenv.  Generated trainer arguments must not embed host/user paths.
    assert not any("score" in argument or any(prefix in argument for prefix in ("/home/", "/mnt/", "/root/")) for argument in command[1:])


def test_portable_plan_does_not_start_services(tmp_path, monkeypatch, capsys):
    config = tmp_path / "config.yaml"
    config.write_text(
        "benchmark: webshop\nmodel: missing-model\nembedding_model: missing-embedding\n"
        "data_root: missing-data\noutput_dir: missing-output\n"
    )
    start = Mock(side_effect=AssertionError("plan must not start services"))
    monkeypatch.setattr(pool, "start", start)
    assert main(["plan", "--config", str(config)]) == 0
    acquisition = json.loads(capsys.readouterr().out)["acquisition"]
    assert acquisition["strategy"] == "paired_advantage_weighted_teacher"
    assert acquisition["teacher_max_attempts_per_case"] == 10
    start.assert_not_called()


def test_campaign_arguments_use_bundled_runners(tmp_path):
    config = configuration(tmp_path)
    args = campaign_arguments(config, {})
    assert args.memrl_runner.is_file()
    assert args.pool_script.is_file()
    assert args.sft_acquisition == "awt"
    assert args.alfworld_fresh_teacher_a
    assert args.sft_gpus == "2,3"
    assert len(args.policy_deployments) == 2
    assert not hasattr(args, "webshop_seed_root")


def test_python_paths_resolve_before_service_changes_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "config.yaml"
    path.write_text(
        "benchmark: alfworld\nmodel: m\nembedding_model: e\ndata_root: d\noutput_dir: o\n"
        "runtime:\n  python: .venv-rollout/bin/python\n  sft_python: .venv-sft/bin/python\n"
    )
    config = load_config(path)
    assert config.runtime.python == str(tmp_path / ".venv-rollout/bin/python")
    assert config.runtime.sft_python == str(tmp_path / ".venv-sft/bin/python")


def test_python_path_keeps_virtualenv_symlink(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    environment = tmp_path / ".venv-rollout" / "bin"
    environment.mkdir(parents=True)
    (environment / "python").symlink_to("/usr/bin/python3")
    path = tmp_path / "config.yaml"
    path.write_text(
        "benchmark: alfworld\nmodel: m\nembedding_model: e\n"
        "data_root: d\noutput_dir: o\n"
        "runtime:\n  python: .venv-rollout/bin/python\n"
    )

    config = load_config(path)

    assert config.runtime.python == str(environment / "python")


def test_busy_gpu_refuses_to_start(monkeypatch):
    monkeypatch.setattr(
        pool.subprocess,
        "run",
        lambda command, **kwargs: Mock(
            stdout="0, GPU-zero, 0\n1, GPU-one, 42000\n" if "--query-gpu" in command[1] else ""
        ),
    )
    pool.require_idle_gpus([0])
    with pytest.raises(RuntimeError, match="already uses"):
        pool.require_idle_gpus([1])


def test_low_memory_compute_process_is_not_idle(monkeypatch):
    monkeypatch.setattr(
        pool.subprocess,
        "run",
        lambda command, **kwargs: Mock(
            stdout="0, GPU-zero, 512\n" if "--query-gpu" in command[1] else "GPU-zero, 9876\n"
        ),
    )
    with pytest.raises(RuntimeError, match="existing compute process"):
        pool.require_idle_gpus([0])


def test_colocated_servers_cannot_claim_more_than_one_gpu():
    with pytest.raises(ValueError, match="share the last GPU"):
        RuntimeConfig(policy_memory_fraction=0.7, embedding_memory_fraction=0.6)
