"""Typed ALFWorld catalog, optional official backend, and ReAct decoding."""

from __future__ import annotations

import hashlib
import multiprocessing
import re
import threading
import traceback
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar, Literal, Protocol, cast, runtime_checkable

from pydantic import Field, field_validator

from memrl.domain.base import JsonValue, StrictModel, canonical_json

ALFWORLD_QUERY_SCHEMA = "alfworld_retrieval_query/v2"
ALFWORLD_SPLITS = ("train", "valid_seen", "valid_unseen")

ALFWorldSplit = Literal["train", "valid_seen", "valid_unseen"]
ALFWorldTaskFamily = Literal[
    "pick_and_place",
    "pick_clean_then_place",
    "pick_heat_then_place",
    "pick_cool_then_place",
    "look_at_obj",
    "pick_two_obj",
]

# Official ALFWorld numeric task ids used by the validated MemRL 1.0 configs.
ALFWORLD_TASK_TYPE_TO_FAMILY: dict[int, ALFWorldTaskFamily] = {
    1: "pick_and_place",
    2: "look_at_obj",
    3: "pick_clean_then_place",
    4: "pick_heat_then_place",
    5: "pick_cool_then_place",
    6: "pick_two_obj",
}

_FAMILY_PREFIXES: tuple[tuple[str, ALFWorldTaskFamily], ...] = (
    ("pick_clean_then_place", "pick_clean_then_place"),
    ("pick_heat_then_place", "pick_heat_then_place"),
    ("pick_cool_then_place", "pick_cool_then_place"),
    ("pick_and_place", "pick_and_place"),
    ("look_at_obj", "look_at_obj"),
    ("pick_two_obj", "pick_two_obj"),
)

_ACTION_LINE = re.compile(r"^\s*action\s*:\s*(.*?)\s*$", re.IGNORECASE)
_ENTITY = r"[a-z0-9_]+(?: [a-z0-9_]+)* \d+"
# TextWorld/Parsimonious uses process-global parser state that is not safe to
# enter from multiple Python threads. Official Episodes run in separate child
# processes; this lock also protects direct in-process sessions used by tests.
_OFFICIAL_TEXTWORLD_LOCK = threading.RLock()
_ALLOWED_ACTIONS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"look(?: around)?",
        r"inventory",
        rf"go to {_ENTITY}",
        rf"open {_ENTITY}",
        rf"close {_ENTITY}",
        rf"take {_ENTITY} from {_ENTITY}",
        rf"(?:put {_ENTITY} in/on|move {_ENTITY} to) {_ENTITY}",
        rf"clean {_ENTITY} with {_ENTITY}",
        rf"heat {_ENTITY} with {_ENTITY}",
        rf"cool {_ENTITY} with {_ENTITY}",
        rf"slice {_ENTITY} with {_ENTITY}",
        rf"look at {_ENTITY} under {_ENTITY}",
        rf"use {_ENTITY}",
        rf"examine {_ENTITY}",
        rf"toggle {_ENTITY}",
    )
)


class ALFWorldAdapterError(RuntimeError):
    """ALFWorld catalog, protocol, or environment error."""


class ALFWorldActionError(ValueError):
    """Model output does not contain one admissible textual ALFWorld action."""


class ALFWorldCase(StrictModel):
    """One immutable ALFWorld game with a portable public identity."""

    case_id: str = Field(min_length=1)
    split: ALFWorldSplit
    task_family: ALFWorldTaskFamily
    locator: str = Field(min_length=1, exclude=True)
    locator_digest: str = Field(min_length=64, max_length=64)

    @field_validator("case_id")
    @classmethod
    def _portable_id(cls, value: str) -> str:
        if value.startswith(("/", "~")) or "\\" in value:
            raise ValueError("ALFWorld case_id must be portable, not an absolute path")
        return value


class ALFWorldReset(StrictModel):
    """Model-visible initial environment state."""

    observation: str = Field(min_length=1)
    goal: str = Field(min_length=1)
    admissible_commands: list[str] = Field(default_factory=list)


class ALFWorldStep(StrictModel):
    """One authoritative ALFWorld transition."""

    observation: str
    reward: float
    done: bool
    won: bool
    admissible_commands: list[str] = Field(default_factory=list)


@runtime_checkable
class ALFWorldSession(Protocol):
    """A fixed batch-size-one ALFWorld game session."""

    def reset(self) -> ALFWorldReset: ...

    def step(self, action: str) -> ALFWorldStep: ...

    def close(self) -> None: ...


@runtime_checkable
class ALFWorldBackend(Protocol):
    """Catalog and session seam used by the TaskSuite and fake tests."""

    def list_cases(self) -> Sequence[ALFWorldCase]: ...

    def open_session(self, case: ALFWorldCase) -> ALFWorldSession: ...


def task_family_from_text(value: str) -> ALFWorldTaskFamily:
    """Map official game directory text to one of the six ALFWorld families."""
    lowered = value.lower()
    for prefix, family in _FAMILY_PREFIXES:
        if prefix in lowered:
            return family
    raise ALFWorldAdapterError(f"unsupported ALFWorld task family: {value!r}")


def portable_case_id(locator: str, split: ALFWorldSplit) -> str:
    """Build a machine-independent ID from the official task/trial directories."""
    parts = [part for part in Path(locator).parts if part not in {"/", ""}]
    game_index = next(
        (index for index, part in enumerate(parts) if part.endswith((".tw-pddl", ".z8"))),
        len(parts),
    )
    parents = parts[:game_index]
    if len(parents) < 2:
        raise ALFWorldAdapterError(f"cannot derive portable case id from locator: {locator!r}")
    task_dir, trial_dir = parents[-2:]
    task_family_from_text(task_dir)
    return f"alfworld:{split}:{task_dir}/{trial_dir}"


def make_case(locator: str, split: ALFWorldSplit) -> ALFWorldCase:
    """Normalize one private game locator into a portable catalog record."""
    case_id = portable_case_id(locator, split)
    task_dir = case_id.split(":", 2)[-1].split("/", 1)[0]
    path = Path(locator)
    locator_digest = (
        hashlib.sha256(path.read_bytes()).hexdigest()
        if path.is_file()
        else hashlib.sha256(case_id.encode("utf-8")).hexdigest()
    )
    return ALFWorldCase(
        case_id=case_id,
        split=split,
        task_family=task_family_from_text(task_dir),
        locator=locator,
        locator_digest=locator_digest,
    )


def normalize_action(value: str) -> str:
    """Normalize spacing/case without changing ALFWorld entity text."""
    return " ".join(value.strip().lower().split())


def decode_react_action(
    response: str,
    *,
    admissible_commands: Sequence[str] | None = None,
) -> str:
    """Extract exactly one safe single-line ``Action:`` from a ReAct response."""
    matches = [
        match.group(1).strip()
        for line in response.splitlines()
        if (match := _ACTION_LINE.match(line))
    ]
    if len(matches) != 1:
        raise ALFWorldActionError(
            "ALFWorld response must contain exactly one non-empty single-line Action: field"
        )
    action = normalize_action(matches[0])
    if not action or not any(pattern.fullmatch(action) for pattern in _ALLOWED_ACTIONS):
        raise ALFWorldActionError(f"unsupported ALFWorld action grammar: {matches[0]!r}")
    if admissible_commands:
        allowed = {normalize_action(command) for command in admissible_commands}
        if action not in allowed:
            raise ALFWorldActionError("ALFWorld action is not in the current admissible commands")
    return action


def visible_reset_text(raw_observation: str) -> tuple[str, str]:
    """Remove the TextWorld welcome banner and extract the visible task goal."""
    blocks = [block.strip() for block in raw_observation.split("\n\n") if block.strip()]
    if blocks and "welcome" in blocks[0].lower():
        blocks = blocks[1:]
    visible = "\n\n".join(blocks).strip() or raw_observation.strip()
    goal_match = re.search(r"your task is to\s*:\s*(.+)", visible, re.IGNORECASE | re.DOTALL)
    if goal_match is None:
        raise ALFWorldAdapterError(
            "ALFWorld reset observation does not contain a visible task goal"
        )
    goal = goal_match.group(1).strip().splitlines()[0].strip()
    if not visible or not goal:
        raise ALFWorldAdapterError("ALFWorld reset produced empty visible state or goal")
    return visible, goal


def retrieval_query(
    task_family: ALFWorldTaskFamily,
    goal: str,
    visible_observation: str,
) -> str:
    """Freeze the one-time semantic descriptor used by retrieval and Memory."""
    return canonical_json(
        {
            "schema": ALFWORLD_QUERY_SCHEMA,
            "task_family": task_family,
            "goal": goal.strip(),
            "visible_observation": visible_observation.strip(),
        }
    )


def _slot(info: Mapping[str, Any], key: str, default: Any) -> Any:
    value = info.get(key, default)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return value[0] if value else default
    return value


class _OfficialSession:
    def __init__(self, environment: Any) -> None:
        self._environment = environment
        self._closed = False

    def reset(self) -> ALFWorldReset:
        with _OFFICIAL_TEXTWORLD_LOCK:
            observations, info = self._environment.reset()
        visible, goal = visible_reset_text(str(observations[0]))
        admissible = cast(Sequence[str], _slot(info, "admissible_commands", []))
        return ALFWorldReset(
            observation=visible,
            goal=goal,
            admissible_commands=[normalize_action(item) for item in admissible],
        )

    def step(self, action: str) -> ALFWorldStep:
        with _OFFICIAL_TEXTWORLD_LOCK:
            observations, rewards, dones, info = self._environment.step([action])
        admissible = cast(Sequence[str], _slot(info, "admissible_commands", []))
        return ALFWorldStep(
            observation=str(observations[0]).strip(),
            reward=float(rewards[0]),
            done=bool(dones[0]),
            won=bool(_slot(info, "won", False)),
            admissible_commands=[normalize_action(item) for item in admissible],
        )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            close = getattr(self._environment, "close", None)
            if close is not None:
                with _OFFICIAL_TEXTWORLD_LOCK:
                    close()


def _create_official_environment(config_path: str, locator: str) -> Any:
    """Create one official batch-size-one environment inside its owner process."""
    try:
        import textworld
        import yaml
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "ALFWorld support is optional; install with `uv sync --extra alfworld`"
        ) from exc
    loaded = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ALFWorldAdapterError("ALFWorld config root must be a mapping")
    config = cast(dict[str, Any], loaded)
    wrappers = [AlfredDemangler(shuffle=False), AlfredInfos]
    request_infos = textworld.EnvInfos(
        won=True,
        admissible_commands=True,
        extras=["gamefile"],
    )
    training_method = str(config.get("general", {}).get("training_method", "dagger"))
    method_config = config.get(training_method, {})
    max_steps = int(method_config.get("training", {}).get("max_nb_steps_per_episode", 50))
    env_id = textworld.gym.register_games(
        [locator],
        request_infos,
        batch_size=1,
        auto_reset=False,
        asynchronous=False,
        max_episode_steps=max_steps,
        wrappers=wrappers,
    )
    return textworld.gym.make(env_id)


def _official_worker_main(connection: Any, config_path: str, locator: str) -> None:
    """Own one TextWorld parser/environment and serve synchronous session RPCs."""
    environment: Any | None = None
    try:
        environment = _create_official_environment(config_path, locator)
        connection.send({"ok": True, "kind": "ready", "pid": multiprocessing.current_process().pid})
        while True:
            request = connection.recv()
            request_id = int(request["request_id"])
            operation = str(request["operation"])
            if operation == "close":
                connection.send({"ok": True, "request_id": request_id, "result": None})
                break
            try:
                session = _OfficialSession(environment)
                if operation == "reset":
                    result: JsonValue = session.reset().model_dump(mode="json")
                elif operation == "step":
                    result = session.step(str(request["action"])).model_dump(mode="json")
                else:
                    raise ALFWorldAdapterError(f"unknown ALFWorld worker operation: {operation}")
                connection.send({"ok": True, "request_id": request_id, "result": result})
            except Exception as exc:
                connection.send(
                    {
                        "ok": False,
                        "request_id": request_id,
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                        "traceback": traceback.format_exc(limit=20),
                    }
                )
    except Exception as exc:
        with suppress(BrokenPipeError, EOFError, OSError):
            connection.send(
                {
                    "ok": False,
                    "kind": "startup_error",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(limit=20),
                }
            )
    finally:
        if environment is not None:
            close = getattr(environment, "close", None)
            if close is not None:
                with suppress(Exception):
                    close()
        connection.close()


class _ProcessOfficialSession:
    """A crash-recoverable process-isolated official ALFWorld session."""

    def __init__(
        self,
        config_path: Path,
        locator: str,
        *,
        rpc_timeout_seconds: float = 300.0,
        process_context: Any | None = None,
        worker_target: Any = _official_worker_main,
    ) -> None:
        self._config_path = str(config_path)
        self._locator = locator
        self._timeout = rpc_timeout_seconds
        self._context = process_context or multiprocessing.get_context("spawn")
        self._worker_target = worker_target
        self._connection: Any | None = None
        self._process: Any | None = None
        self._request_id = 0
        self._closed = False
        self._prefix: list[tuple[str, ALFWorldStep]] = []
        try:
            self._start_worker()
        except BaseException:
            self._discard_worker()
            raise

    @property
    def worker_pid(self) -> int | None:
        return None if self._process is None else cast(int | None, self._process.pid)

    def _start_worker(self) -> None:
        parent, child = self._context.Pipe(duplex=True)
        process = self._context.Process(
            target=self._worker_target,
            args=(child, self._config_path, self._locator),
            name="memrl-alfworld-env",
        )
        process.start()
        child.close()
        self._connection = parent
        self._process = process
        response = self._receive("startup")
        if not response.get("ok") or response.get("kind") != "ready":
            self._discard_worker()
            self._raise_remote(response, operation="startup")

    def _receive(self, operation: str) -> dict[str, Any]:
        connection = self._connection
        if connection is None:
            raise ALFWorldAdapterError(f"ALFWorld worker unavailable during {operation}")
        if not connection.poll(self._timeout):
            raise TimeoutError(f"ALFWorld worker timed out during {operation}")
        try:
            response = connection.recv()
        except (EOFError, BrokenPipeError, OSError) as exc:
            raise ConnectionError(f"ALFWorld worker disconnected during {operation}") from exc
        if not isinstance(response, dict):
            raise ALFWorldAdapterError("ALFWorld worker returned a malformed response")
        return cast(dict[str, Any], response)

    @staticmethod
    def _raise_remote(response: Mapping[str, Any], *, operation: str) -> None:
        error_type = str(response.get("error_type", "WorkerError"))
        message = str(response.get("message", "unknown worker error"))
        raise ALFWorldAdapterError(f"ALFWorld worker {operation} failed ({error_type}): {message}")

    def _rpc(self, operation: str, *, action: str | None = None) -> JsonValue:
        connection = self._connection
        if connection is None:
            raise ConnectionError("ALFWorld worker is not connected")
        self._request_id += 1
        request: dict[str, JsonValue] = {
            "request_id": self._request_id,
            "operation": operation,
        }
        if action is not None:
            request["action"] = action
        connection.send(request)
        response = self._receive(operation)
        if int(response.get("request_id", -1)) != self._request_id:
            raise ALFWorldAdapterError("ALFWorld worker response request_id mismatch")
        if not response.get("ok"):
            self._raise_remote(response, operation=operation)
        return cast(JsonValue, response.get("result"))

    def _discard_worker(self) -> None:
        connection, process = self._connection, self._process
        self._connection = None
        self._process = None
        if connection is not None:
            connection.close()
        if process is not None:
            if process.is_alive():
                process.terminate()
            process.join(timeout=10.0)
            if process.is_alive():
                process.kill()
                process.join(timeout=10.0)

    def _recover(self) -> None:
        prefix = list(self._prefix)
        self._discard_worker()
        self._start_worker()
        ALFWorldReset.model_validate(self._rpc("reset"))
        for action, expected in prefix:
            replayed = ALFWorldStep.model_validate(self._rpc("step", action=action))
            if replayed != expected:
                raise ALFWorldAdapterError("ALFWorld worker recovery replay diverged")

    def reset(self) -> ALFWorldReset:
        if self._closed:
            raise ALFWorldAdapterError("ALFWorld session is closed")
        self._prefix.clear()
        return ALFWorldReset.model_validate(self._rpc("reset"))

    def step(self, action: str) -> ALFWorldStep:
        if self._closed:
            raise ALFWorldAdapterError("ALFWorld session is closed")
        try:
            result = ALFWorldStep.model_validate(self._rpc("step", action=action))
        except (ConnectionError, TimeoutError, BrokenPipeError, EOFError, OSError):
            self._recover()
            result = ALFWorldStep.model_validate(self._rpc("step", action=action))
        self._prefix.append((action, result))
        return result

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if (
                self._connection is not None
                and self._process is not None
                and self._process.is_alive()
            ):
                self._rpc("close")
                self._process.join(timeout=10.0)
        except (ALFWorldAdapterError, ConnectionError, TimeoutError, OSError):
            pass
        finally:
            self._discard_worker()


class OfficialALFWorldBackend:
    """Lazy adapter over the official ALFWorld/TextWorld package and data."""

    _OFFICIAL_SPLIT: ClassVar[dict[ALFWorldSplit, str]] = {
        "train": "train",
        "valid_seen": "eval_in_distribution",
        "valid_unseen": "eval_out_of_distribution",
    }

    def __init__(self, config_path: str | Path) -> None:
        self._config_path = Path(config_path).expanduser().resolve()
        if not self._config_path.is_file():
            raise ALFWorldAdapterError(f"ALFWorld config does not exist: {self._config_path}")
        self._config = self._load_config()
        self._cases: list[ALFWorldCase] | None = None

    @staticmethod
    def _imports() -> tuple[Any, Any, Any, Any]:
        try:
            import textworld
            from alfworld.agents.environment.alfred_tw_env import (
                AlfredDemangler,
                AlfredInfos,
                AlfredTWEnv,
            )
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "ALFWorld support is optional; install with `uv sync --extra alfworld` "
                "and install the official ALFWorld data on the GPU machine"
            ) from exc
        return textworld, AlfredTWEnv, AlfredDemangler, AlfredInfos

    def _load_config(self) -> dict[str, Any]:
        try:
            import yaml
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "ALFWorld config loading requires the optional `alfworld` extra"
            ) from exc
        loaded = yaml.safe_load(self._config_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ALFWorldAdapterError("ALFWorld config root must be a mapping")
        return cast(dict[str, Any], loaded)

    def list_cases(self) -> Sequence[ALFWorldCase]:
        if self._cases is None:
            _textworld, controller_type, _demangler, _infos = self._imports()
            cases: list[ALFWorldCase] = []
            for split in ALFWORLD_SPLITS:
                typed_split = cast(ALFWorldSplit, split)
                controller = controller_type(
                    self._config, train_eval=self._OFFICIAL_SPLIT[typed_split]
                )
                cases.extend(make_case(path, typed_split) for path in controller.game_files)
            ordered = sorted(cases, key=lambda item: item.case_id)
            if len({case.case_id for case in ordered}) != len(ordered):
                raise ALFWorldAdapterError("ALFWorld catalog contains duplicate portable case ids")
            self._cases = ordered
        return list(self._cases)

    def environment_digest(self) -> str:
        """Bind the exact official YAML bytes without exposing its absolute path."""
        return hashlib.sha256(self._config_path.read_bytes()).hexdigest()

    def open_session(self, case: ALFWorldCase) -> ALFWorldSession:
        # TextWorld/Parsimonious has process-global parser state.  Each active
        # Episode therefore owns a spawn child instead of contending on one
        # process-wide lock.  LLM turns remain independently asynchronous.
        return _ProcessOfficialSession(self._config_path, case.locator)


def catalog_digest(cases: Sequence[ALFWorldCase]) -> str:
    """Hash private locators without exposing them in the public snapshot."""
    document: list[JsonValue] = [
        {
            "case_id": case.case_id,
            "split": case.split,
            "task_family": case.task_family,
            "locator_digest": case.locator_digest,
        }
        for case in sorted(cases, key=lambda item: item.case_id)
    ]
    return hashlib.sha256(canonical_json(document).encode("utf-8")).hexdigest()
