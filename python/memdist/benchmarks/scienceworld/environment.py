"""Text-only ScienceWorld 1.2.3 adapter for the AgentGym task catalog.

This module intentionally does not import :mod:`scienceworld` at import time.
That keeps catalog and interface tests CPU-only; it is not evidence that the
Java simulator can start.

Protocol sources:

* https://github.com/aim-uofa/Self-Distillation-AgentRL/blob/master/agent_system/scienceworld_protocol.py
* https://github.com/aim-uofa/Self-Distillation-AgentRL/blob/master/launchers/prepare_scienceworld.py
* https://huggingface.co/datasets/AgentGym/AgentGym-RL-Data-ID

The released ``sciworld_N`` IDs use the catalog order below.  Never sort task
names and never substitute SEED's independently generated variation indices.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

SCIENCEWORLD_VERSION = "1.2.3"
AGENTGYM_DATA_REPO = "AgentGym/AgentGym-RL-Data-ID"
AGENTGYM_DATA_REVISION = "99d0b7923bf126d9c6cdea5f362d2d41ccb5d493"
AGENTGYM_TRAIN_SOURCE = "train/sciworld_train.json"
AGENTGYM_EVAL_SOURCE = "eval/sciworld_test.json"
SOURCE_TRAIN_COUNT = 2120
DISJOINT_TRAIN_COUNT = 2059
EVAL_COUNT = 200

MAX_STEPS = 20
HISTORY_TURNS = 2
PROMPT_TOKEN_BUDGET = 4096


# (AgentGym type ID, ScienceWorld task name, number of variations, category).
# This is the ScienceWorld 1.2.3 ID2TASK order with the seven AgentGym-excluded
# families omitted.  The cumulative offset defines the public sciworld_N ID.
TASK_CATALOG: tuple[tuple[str, str, int, str], ...] = (
    ("1-1", "boil", 30, "state_change"),
    ("1-2", "melt", 30, "state_change"),
    ("1-3", "freeze", 30, "state_change"),
    ("1-4", "change-the-state-of-matter-of", 30, "state_change"),
    ("2-1", "use-thermometer", 540, "measure"),
    ("2-2", "measure-melting-point-known-substance", 436, "measure"),
    ("2-3", "measure-melting-point-unknown-substance", 300, "measure"),
    ("3-1", "power-component", 20, "power"),
    ("3-2", "power-component-renewable-vs-nonrenewable-energy", 20, "power"),
    ("3-3", "test-conductivity", 900, "test_conductivity"),
    ("3-4", "test-conductivity-of-unknown-substances", 600, "test_conductivity"),
    ("4-1", "find-living-thing", 300, "find"),
    ("4-2", "find-non-living-thing", 300, "find"),
    ("4-3", "find-plant", 300, "find"),
    ("4-4", "find-animal", 300, "find"),
    ("6-1", "chemistry-mix", 32, "chemistry_mix"),
    ("6-2", "chemistry-mix-paint-secondary-color", 36, "chemistry_mix"),
    ("6-3", "chemistry-mix-paint-tertiary-color", 36, "chemistry_mix"),
    ("7-1", "lifespan-longest-lived", 125, "lifespan"),
    ("7-2", "lifespan-shortest-lived", 125, "lifespan"),
    ("7-3", "lifespan-longest-lived-then-shortest-lived", 125, "lifespan"),
    ("8-1", "identify-life-stages-1", 14, "life_stages"),
    ("8-2", "identify-life-stages-2", 10, "life_stages"),
)

EXCLUDED_TASK_TYPES = frozenset({"5-1", "5-2", "9-1", "9-2", "9-3", "10-1", "10-2"})
CATALOG_SIZE = sum(entry[2] for entry in TASK_CATALOG)


@dataclass(frozen=True)
class ScienceWorldCase:
    case_id: str
    task_type: str
    task_name: str
    variation_id: int
    category: str


class ScienceWorldEnvLike(Protocol):
    tasks: Mapping[str, str]

    def get_max_variations(self, task_name: str) -> int: ...
    def load(self, task_name: str, variation_idx: int, simplification_str: str) -> None: ...
    def reset(self) -> tuple[str, Mapping[str, Any]]: ...
    def step(self, action: str) -> tuple[str, float, bool, Mapping[str, Any]]: ...
    def get_task_description(self) -> str: ...
    def get_possible_actions(self) -> list[str]: ...
    def look(self) -> str: ...
    def inventory(self) -> str: ...
    def close(self) -> None: ...


def resolve_case(case_id: str) -> ScienceWorldCase:
    """Resolve a canonical AgentGym ID without importing the simulator."""

    if not isinstance(case_id, str) or not case_id.startswith("sciworld_"):
        raise ValueError(f"invalid AgentGym ScienceWorld ID: {case_id!r}")
    suffix = case_id.removeprefix("sciworld_")
    if not suffix.isdecimal():
        raise ValueError(f"invalid AgentGym ScienceWorld ID: {case_id!r}")
    index = int(suffix)
    if suffix != str(index):
        raise ValueError(f"noncanonical AgentGym ScienceWorld ID: {case_id!r}")

    offset = 0
    for task_type, task_name, count, category in TASK_CATALOG:
        if offset <= index < offset + count:
            return ScienceWorldCase(
                case_id=case_id,
                task_type=task_type,
                task_name=task_name,
                variation_id=index - offset,
                category=category,
            )
        offset += count
    raise ValueError(f"ScienceWorld ID outside pinned {offset}-item catalog: {case_id!r}")


def verify_simulator_catalog(env: ScienceWorldEnvLike) -> None:
    """Reject simulators whose native task order differs from AgentGym IDs."""

    actual = [
        (task_type, task_name, int(env.get_max_variations(task_name)))
        for task_type, task_name in env.tasks.items()
        if task_type not in EXCLUDED_TASK_TYPES
    ]
    expected = [entry[:3] for entry in TASK_CATALOG]
    if actual != expected:
        raise RuntimeError(
            "ScienceWorld simulator catalog differs from pinned AgentGym/1.2.3 order"
        )


def create_scienceworld_123(jar_path: str | None = None) -> ScienceWorldEnvLike:
    """Create the real single-process environment; Java is required here only."""

    import scienceworld  # type: ignore[import-not-found]  # lazy by design
    from scienceworld import ScienceWorldEnv  # type: ignore[import-not-found]

    version = getattr(scienceworld, "__version__", None)
    if version != SCIENCEWORLD_VERSION:
        raise RuntimeError(f"ScienceWorld {SCIENCEWORLD_VERSION} required, found {version!r}")
    from memdist.benchmarks.scienceworld.dependencies import configure_py4j

    configure_py4j()
    env = ScienceWorldEnv("", jar_path, envStepLimit=MAX_STEPS)
    verify_simulator_catalog(env)
    return env


class ScienceWorldTextAdapter:
    """One-case text adapter with a 20-step limit and public observations.

    ``look`` and ``inventory`` are the simulator's free observation methods,
    not additional ``step`` calls. Action templates describe the public command
    language, not oracle action-object combinations or a solution path. Native
    scores remain unchanged, including negative values.
    """

    def __init__(
        self,
        env: ScienceWorldEnvLike | None = None,
        *,
        env_factory: Callable[[], ScienceWorldEnvLike] | None = None,
        verify_catalog: bool = True,
    ) -> None:
        if env is not None and env_factory is not None:
            raise ValueError("provide env or env_factory, not both")
        self._env = env
        self._env_factory = env_factory or create_scienceworld_123
        self._verify_catalog = verify_catalog
        self._catalog_verified = False
        self._case: ScienceWorldCase | None = None
        self._goal = ""
        self._observation = ""
        self._steps = 0
        self._history: deque[dict[str, Any]] = deque(maxlen=HISTORY_TURNS)

    @property
    def prompt_token_budget(self) -> int:
        """Budget to be enforced by the tokenizer-aware runtime."""

        return PROMPT_TOKEN_BUDGET

    def _get_env(self) -> ScienceWorldEnvLike:
        if self._env is None:
            self._env = self._env_factory()
        if self._verify_catalog and not self._catalog_verified:
            verify_simulator_catalog(self._env)
            self._catalog_verified = True
        return self._env

    @staticmethod
    def _task_score(info: Mapping[str, Any]) -> float:
        value = info.get("task_score", info.get("score", 0.0))
        score = float(value)
        if score != score or score in (float("inf"), float("-inf")):
            raise ValueError(f"non-finite ScienceWorld task score: {value!r}")
        return score

    def reset(self, case_id: str) -> dict[str, Any]:
        case = resolve_case(case_id)
        env = self._get_env()
        env.load(case.task_name, case.variation_id, "")
        observation, info = env.reset()
        self._case = case
        self._goal = str(env.get_task_description())
        self._observation = str(observation)
        self._steps = 0
        self._history.clear()
        return self._state(
            reward=0.0,
            task_score=self._task_score(info),
            terminated=False,
            truncated=False,
        )

    def step(self, action: str) -> dict[str, Any]:
        if self._case is None:
            raise RuntimeError("reset(case_id) must be called before step(action)")
        if not isinstance(action, str) or not action.strip():
            raise ValueError("ScienceWorld action must be a non-empty string")
        if self._steps >= MAX_STEPS:
            raise RuntimeError(f"ScienceWorld episode already reached {MAX_STEPS} steps")

        observation, reward, terminated, info = self._get_env().step(action)
        self._steps += 1
        self._observation = str(observation)
        score = self._task_score(info)
        truncated = self._steps >= MAX_STEPS and not bool(terminated)
        self._history.append(
            {
                "action": action,
                "observation": self._observation,
                "reward": float(reward),
                "task_score": score,
            }
        )
        return self._state(
            reward=float(reward),
            task_score=score,
            terminated=bool(terminated),
            truncated=truncated,
        )

    def _state(
        self,
        *,
        reward: float,
        task_score: float,
        terminated: bool,
        truncated: bool,
    ) -> dict[str, Any]:
        assert self._case is not None
        # Native 1.2.3 supports these public, non-time-advancing observations.
        # Older lightweight test backends may omit them; never synthesize state.
        env = self._get_env()
        public_context: dict[str, Any] = {}
        for method_name in ("look", "inventory"):
            method = getattr(env, method_name, None)
            if callable(method):
                value = method()
                if not isinstance(value, str):
                    raise TypeError(f"ScienceWorld {method_name} must return text")
                public_context[method_name] = value
        templates = getattr(env, "get_possible_actions", None)
        if callable(templates):
            values = templates()
            if not isinstance(values, (list, tuple)) or any(
                not isinstance(value, str) for value in values
            ):
                raise TypeError("ScienceWorld action templates must be a sequence of strings")
            excluded_templates = {"reset task", "task", "help", "quit"}
            public_context["action_templates"] = [
                value for value in values if value not in excluded_templates
            ]
        return {
            "case_id": self._case.case_id,
            "task": self._case.task_name,
            "task_type": self._case.task_type,
            "variation": self._case.variation_id,
            "category": self._case.category,
            "goal": self._goal,
            "observation": self._observation,
            "public_context": public_context,
            "reward": reward,
            "task_score": task_score,
            "success": task_score >= 100.0,
            "terminated": terminated,
            "truncated": truncated,
            "done": terminated or truncated,
            "step_count": self._steps,
            "max_steps": MAX_STEPS,
            "history": list(self._history),
            "history_turns": HISTORY_TURNS,
            "prompt_token_budget": PROMPT_TOKEN_BUDGET,
        }

    def close(self) -> None:
        if self._env is not None:
            self._env.close()


__all__ = [
    "AGENTGYM_DATA_REPO",
    "AGENTGYM_DATA_REVISION",
    "AGENTGYM_EVAL_SOURCE",
    "AGENTGYM_TRAIN_SOURCE",
    "CATALOG_SIZE",
    "DISJOINT_TRAIN_COUNT",
    "EVAL_COUNT",
    "HISTORY_TURNS",
    "MAX_STEPS",
    "PROMPT_TOKEN_BUDGET",
    "SCIENCEWORLD_VERSION",
    "SOURCE_TRAIN_COUNT",
    "TASK_CATALOG",
    "ScienceWorldCase",
    "ScienceWorldTextAdapter",
    "create_scienceworld_123",
    "resolve_case",
    "verify_simulator_catalog",
]
