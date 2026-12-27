from pathlib import Path
from types import SimpleNamespace

from memdist.benchmarks import memrl_batch_runner
from memdist.benchmarks.memrl_batch_runner import _force_memory_access, _inject_memory_seed
from memrl.contracts.task import RetrievalQueryProvider


class _Environment:
    def memory_mutable(self) -> bool:
        return True

    def retrieval_query_text(self) -> str:
        return '{"schema":"alfworld_retrieval_query/v2"}'


class _Suite:
    def create_environment(self, instance, episode):
        return _Environment()


class _LegacyEnvironment:
    def initial_agent_input(self):
        return SimpleNamespace(
            messages=[
                SimpleNamespace(role="system", content="ignored"),
                SimpleNamespace(role="user", content="  legacy query  "),
            ]
        )


class _LegacySuite:
    def create_environment(self, instance, episode):
        return _LegacyEnvironment()


def test_memory_access_is_independent_of_the_dataset_split() -> None:
    runner = SimpleNamespace(ALFWorldTaskSuite=_Suite)
    _force_memory_access(runner, "read_only")
    environment = runner.ALFWorldTaskSuite().create_environment(None, None)
    assert not environment.memory_mutable()


def test_webshop_suite_receives_memory_access_proxy() -> None:
    runner = SimpleNamespace(WebShopTaskSuite=_Suite)
    _force_memory_access(runner, "read_write")
    environment = runner.WebShopTaskSuite().create_environment(None, None)
    assert environment.memory_mutable()


def test_memory_access_proxy_preserves_semantic_retrieval_query() -> None:
    runner = SimpleNamespace(ALFWorldTaskSuite=_Suite)
    _force_memory_access(runner, "read_write")
    environment = runner.ALFWorldTaskSuite().create_environment(None, None)

    assert isinstance(environment, RetrievalQueryProvider)
    assert environment.retrieval_query_text() == '{"schema":"alfworld_retrieval_query/v2"}'


def test_memory_access_proxy_preserves_legacy_query_fallback() -> None:
    runner = SimpleNamespace(ALFWorldTaskSuite=_LegacySuite)
    _force_memory_access(runner, "read_only")
    environment = runner.ALFWorldTaskSuite().create_environment(None, None)

    assert not isinstance(environment, RetrievalQueryProvider)
    assert environment.initial_agent_input().messages[1].content == "  legacy query  "


def test_memory_seed_is_supplied_only_to_memory_arms(monkeypatch) -> None:
    class Seed:
        def __init__(self, **values):
            self.values = values

    class Prune:
        def __init__(self, **values):
            self.values = values

    monkeypatch.setattr("memrl.experiment.memory_seed.CheckpointMemorySeed", Seed)
    monkeypatch.setattr("memrl.experiment.memory_seed.PrunedMemorySeedConfig", Prune, raising=False)

    captured = {}

    def deps(*args, **kwargs):
        captured.update(kwargs)
        return kwargs

    runner = SimpleNamespace(ExperimentDeps=deps)
    _inject_memory_seed(
        runner,
        checkpoint_dir=Path("/checkpoint"),
        artifact_root=Path("/artifacts"),
        manifest_hash="manifest",
        prune_fraction=0.2,
    )
    runner.ExperimentDeps()
    factory = captured["memory_seed_factory"]
    assert factory(SimpleNamespace(arm_id="A"), None) is None
    assert factory(SimpleNamespace(arm_id="C"), None).values["pruned_memory"].values == {
        "prune_fraction": 0.2,
        "utility_mode": "reset",
        "reset_value": 0.0,
        "missing_value": 0.0,
    }


def test_webshop_dynamic_cli_patches_loaded_runner_and_is_not_forwarded(monkeypatch) -> None:
    forwarded: list[str] = []
    patched: list[tuple[object, float, int]] = []
    runner = SimpleNamespace(
        WebShopTaskSuite=_Suite,
        main=lambda arguments: forwarded.extend(arguments) or 0,
    )
    monkeypatch.setattr(memrl_batch_runner, "_load_runner", lambda path: runner)
    monkeypatch.setattr(
        "memdist.benchmarks.webshop.dynamic_memory.enable_dynamic_memory",
        lambda loaded, score_margin, min_selected_count: patched.append(
            (loaded, score_margin, min_selected_count)
        ),
    )

    result = memrl_batch_runner.main(
        [
            "--memrl-runner",
            "/runner.py",
            "--memory-access",
            "read_only",
            "--webshop-dynamic-memory-score-margin",
            "1.0",
            "--experiment-config",
            "/experiment.json",
        ]
    )

    assert result == 0
    assert patched == [(runner, 1.0, 1)]
    assert forwarded == ["--experiment-config", "/experiment.json"]
