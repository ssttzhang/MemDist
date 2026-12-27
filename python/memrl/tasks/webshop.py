"""Typed WebShop catalog, CPU session adapter, and strict ReAct decoding."""

from __future__ import annotations

import hashlib
import re
import threading
from collections.abc import Mapping, Sequence
from copy import copy, deepcopy
from pathlib import Path
from typing import Any, Literal, Protocol, overload, runtime_checkable

from pydantic import Field, field_validator

from memdist.benchmarks.webshop.environment.runtime import WebShopAssets, create_text_environment
from memrl.domain.base import StrictModel, canonical_json

WEBSHOP_QUERY_SCHEMA = "webshop_retrieval_query/v1"
WEBSHOP_SPLITS = ("train", "valid", "test")
WEBSHOP_PROMPT_CONTRACTS = (
    "plain_thought_action_v1",
    "concise_native_thinking_action_v1",
    "seed_xml_action_v1",
    "seed_xml_think_action_v1",
)

WebShopSplit = Literal["train", "valid", "test"]
WebShopPromptContract = Literal[
    "plain_thought_action_v1",
    "concise_native_thinking_action_v1",
    "seed_xml_action_v1",
    "seed_xml_think_action_v1",
]

_THOUGHT_LINE = re.compile(r"^thought\s*:\s*(.+)$", re.IGNORECASE)
_ACTION_LINE = re.compile(r"^action\s*:\s*(.+)$", re.IGNORECASE)
_ACTION = re.compile(r"^(search|click)\[([^\[\]\r\n]+)\]$", re.IGNORECASE)


class WebShopAdapterError(RuntimeError):
    """WebShop catalog, dependency, or environment error."""


class WebShopActionError(ValueError):
    """A model response is not one safe WebShop Thought/Action turn."""


class _CopyOnAccessGoals(Sequence[Mapping[str, Any]]):
    """Share the catalog while giving every upstream session its own goal."""

    def __init__(self, goals: Sequence[Mapping[str, Any]]) -> None:
        self._goals = goals

    def __len__(self) -> int:
        return len(self._goals)

    @overload
    def __getitem__(self, index: int) -> Mapping[str, Any]: ...

    @overload
    def __getitem__(self, index: slice) -> list[Mapping[str, Any]]: ...

    def __getitem__(self, index: int | slice) -> Mapping[str, Any] | list[Mapping[str, Any]]:
        if isinstance(index, slice):
            return [deepcopy(goal) for goal in self._goals[index]]
        return deepcopy(self._goals[index])


class WebShopCase(StrictModel):
    """One deterministic goal index in the seeded WebShop catalog."""

    case_id: str = Field(min_length=1)
    split: WebShopSplit
    goal_index: int = Field(ge=0)

    @field_validator("case_id")
    @classmethod
    def _portable_id(cls, value: str) -> str:
        if value.startswith(("/", "~")) or "\\" in value:
            raise ValueError("WebShop case_id must be portable")
        return value


class WebShopAvailableActions(StrictModel):
    """The model-visible actions on one WebShop page."""

    has_search_bar: bool = False
    clickables: list[str] = Field(default_factory=list)


class WebShopReset(StrictModel):
    """The complete model-visible initial state for one shopping goal."""

    observation: str = Field(min_length=1)
    goal: str = Field(min_length=1)
    available_actions: WebShopAvailableActions


class WebShopStep(StrictModel):
    """One authoritative transition using the original WebShop reward."""

    observation: str
    reward: float
    done: bool
    success: bool
    task_score: float
    available_actions: WebShopAvailableActions


@runtime_checkable
class WebShopSession(Protocol):
    """A fixed, batch-size-one WebShop goal session."""

    def reset(self) -> WebShopReset: ...

    def step(self, action: str) -> WebShopStep: ...

    def close(self) -> None: ...


@runtime_checkable
class WebShopBackend(Protocol):
    """Catalog and session seam used by TaskSuite and deterministic fakes."""

    def list_cases(self) -> Sequence[WebShopCase]: ...

    def open_session(self, case: WebShopCase) -> WebShopSession: ...


def normalize_text(value: str) -> str:
    """Normalize whitespace and case exactly as the text WebShop does."""
    return " ".join(value.strip().lower().split())


def normalize_available_actions(value: Mapping[str, Any] | None) -> WebShopAvailableActions:
    """Copy the raw environment affordances into a stable typed value."""
    document = dict(value or {})
    raw_clickables = document.get("clickables", [])
    has_search_bar = bool(document.get("has_search_bar", False))
    if not isinstance(raw_clickables, Sequence) or isinstance(raw_clickables, (str, bytes)):
        raise WebShopAdapterError("WebShop clickables must be a sequence of text")
    clickables: list[str] = []
    seen: set[str] = set()
    for raw in raw_clickables:
        if not isinstance(raw, str) or not normalize_text(raw):
            raise WebShopAdapterError("WebShop clickable must be non-empty text")
        normalized = normalize_text(raw)
        # Upstream exposes the HTML search button as clickable text but its
        # step implementation explicitly rejects click[search]. The legal
        # operation on that page is search[<keywords>].
        if has_search_bar and normalized == "search":
            continue
        if normalized not in seen:
            seen.add(normalized)
            clickables.append(normalized)
    return WebShopAvailableActions(
        has_search_bar=has_search_bar,
        clickables=clickables,
    )


def normalize_action(
    action: str,
    *,
    available_actions: WebShopAvailableActions | Mapping[str, Any] | None = None,
) -> str:
    """Normalize and, when supplied, validate against current page affordances."""
    match = _ACTION.fullmatch(action.strip())
    if match is None:
        raise WebShopActionError("WebShop action must be search[...] or click[...] on one line")
    verb = match.group(1).lower()
    argument = normalize_text(match.group(2)).strip("'\"")
    if not argument:
        raise WebShopActionError("WebShop action argument must be non-empty")
    available = (
        available_actions
        if isinstance(available_actions, WebShopAvailableActions)
        else normalize_available_actions(available_actions)
        if available_actions is not None
        else None
    )
    if available is not None:
        if verb == "search" and not available.has_search_bar:
            raise WebShopActionError("WebShop search is unavailable on the current page")
        if verb == "click":
            canonical = {normalize_text(item): item for item in available.clickables}
            if argument not in canonical:
                raise WebShopActionError("WebShop click target is unavailable on the current page")
            argument = canonical[argument]
    return f"{verb}[{argument}]"


def decode_react_action(
    response: str,
    *,
    available_actions: WebShopAvailableActions | Mapping[str, Any] | None = None,
) -> str:
    """Decode exactly ``Thought:`` then ``Action:``; XML is never accepted."""
    if "<think" in response.lower() or "<action" in response.lower():
        raise WebShopActionError("WebShop uses Thought:/Action:, not XML tags")
    lines = [line.strip() for line in response.splitlines() if line.strip()]
    if len(lines) != 2:
        raise WebShopActionError("WebShop response must contain exactly two non-empty lines")
    thought = _THOUGHT_LINE.fullmatch(lines[0])
    action = _ACTION_LINE.fullmatch(lines[1])
    if thought is None or action is None or not thought.group(1).strip():
        raise WebShopActionError("WebShop response must be Thought: followed by Action:")
    return normalize_action(action.group(1), available_actions=available_actions)


def decode_webshop_action(
    response: str,
    *,
    prompt_contract: WebShopPromptContract,
    available_actions: WebShopAvailableActions | Mapping[str, Any] | None = None,
) -> str:
    """Dispatch through one explicitly frozen WebShop response contract."""
    if prompt_contract in {
        "plain_thought_action_v1",
        "concise_native_thinking_action_v1",
    }:
        return decode_react_action(response, available_actions=available_actions)
    if prompt_contract in {"seed_xml_action_v1", "seed_xml_think_action_v1"}:
        lowered = response.lower()
        action_start = lowered.find("<action>")
        action_end = lowered.find("</action>")
        if (
            action_start < 0
            or action_end < 0
            or (
                prompt_contract == "seed_xml_think_action_v1"
                and ("<think>" not in lowered or "</think>" not in lowered)
            )
            or re.search(r"[\u4e00-\u9fff]", response)
        ):
            raise WebShopActionError("WebShop XML response is missing required tags")
        action = response[action_start + len("<action>") : action_end].strip()
        return normalize_action(action, available_actions=available_actions)
    raise WebShopActionError(f"unsupported WebShop prompt contract: {prompt_contract!r}")


def retrieval_query(goal: str, visible_observation: str) -> str:
    """Use the goal and complete initial visible observation for retrieval."""
    goal = goal.strip()
    visible_observation = visible_observation.strip()
    if not goal or not visible_observation:
        raise WebShopAdapterError("WebShop retrieval query fields must be non-empty")
    return canonical_json(
        {
            "schema": WEBSHOP_QUERY_SCHEMA,
            "task_family": "shopping",
            "goal": goal,
            "visible_observation": visible_observation,
        }
    )


def make_case(
    goal_index: int,
    *,
    split: WebShopSplit | None = None,
    test_count: int = 500,
) -> WebShopCase:
    """Create one goal identity, with an explicit split for new campaigns."""
    if goal_index < 0 or test_count < 0:
        raise WebShopAdapterError("WebShop goal indices must be non-negative")
    resolved_split: WebShopSplit = split or ("test" if goal_index < test_count else "train")
    return WebShopCase(
        case_id=f"webshop:{resolved_split}:{goal_index:06d}",
        split=resolved_split,
        goal_index=goal_index,
    )


class _OfficialSession:
    """Wrap WebAgentTextEnv and latch its implicit done-time auto-reset boundary."""

    def __init__(self, environment: Any, case: WebShopCase) -> None:
        self._environment = environment
        self._case = case
        self._closed = False
        self._terminal = False
        self._available = WebShopAvailableActions()

    def _actions(self) -> WebShopAvailableActions:
        return normalize_available_actions(self._environment.get_available_actions())

    def reset(self) -> WebShopReset:
        if self._closed:
            raise WebShopAdapterError("WebShop session is closed")
        observations, _info = self._environment.reset(session=self._case.goal_index)
        goal = str(getattr(self._environment, "instruction_text", "")).strip()
        # Upstream WebShop reads the rendered <h4>, whose text includes the
        # presentation label.  Keep that label in the visible observation,
        # but do not treat it as part of the task instruction itself.
        if goal.startswith("Instruction:"):
            goal = goal.removeprefix("Instruction:").strip()
        observation = str(observations).strip()
        if not observation or not goal:
            raise WebShopAdapterError("WebShop reset returned empty visible state or goal")
        self._terminal = False
        self._available = self._actions()
        return WebShopReset(
            observation=observation,
            goal=goal,
            available_actions=self._available,
        )

    def step(self, action: str) -> WebShopStep:
        if self._closed:
            raise WebShopAdapterError("WebShop session is closed")
        if self._terminal:
            raise WebShopAdapterError(
                "WebShop action attempted after terminal state; underlying auto-reset is hidden"
            )
        observation, reward, done, raw_info = self._environment.step(action)
        info = dict(raw_info or {})
        # task_score is diagnostic only. The raw environment reward remains
        # authoritative for strict success, even when a foreign wrapper adds a
        # different task_score field.
        task_score = float(info.get("task_score", reward))
        authoritative_reward = float(reward)
        terminal = bool(done)
        success = terminal and authoritative_reward == 1.0
        self._terminal = terminal
        self._available = WebShopAvailableActions() if terminal else self._actions()
        return WebShopStep(
            observation=str(observation).strip(),
            reward=authoritative_reward,
            done=terminal,
            success=success,
            task_score=task_score,
            available_actions=self._available,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._environment, "close", None)
        if close is not None:
            close()


class OfficialWebShopBackend:
    """Lazy CPU adapter over the built-in simulator and external WebShop assets."""

    _ASSET_NAMES = (
        "items_shuffle_1000.json",
        "items_ins_v2_1000.json",
        "items_human_ins.json",
    )

    def __init__(
        self,
        asset_root: str | Path,
        *,
        case_indices: Sequence[int],
        case_splits: Mapping[int, WebShopSplit] | None = None,
        seed: int = 0,
        test_count: int = 500,
    ) -> None:
        self._assets = WebShopAssets.from_root(asset_root)
        self._seed = seed
        self._test_count = test_count
        try:
            self._assets.validate()
        except FileNotFoundError as exc:
            raise WebShopAdapterError(str(exc)) from exc
        indices = [int(index) for index in case_indices]
        if not indices or len(set(indices)) != len(indices) or min(indices) < 0:
            raise WebShopAdapterError("WebShop case_indices must be non-empty and unique")
        self._max_case_index = max(indices)
        if case_splits is None:
            self._cases = [make_case(index, test_count=test_count) for index in sorted(indices)]
        else:
            if set(case_splits) != set(indices):
                raise WebShopAdapterError("WebShop case_splits must cover the requested indices")
            self._cases = [make_case(index, split=case_splits[index]) for index in sorted(indices)]
        self._cache_lock = threading.Lock()
        self._static_server: Any | None = None
        self._static_goals: tuple[Mapping[str, Any], ...] = ()

    def list_cases(self) -> Sequence[WebShopCase]:
        return list(self._cases)

    def catalog_goals(self) -> Sequence[Mapping[str, Any]]:
        """Return the canonical seeded synthetic goals used to build fixed splits."""

        self._ensure_static_server()
        # Before caching this method returned a newly loaded, caller-owned
        # catalog. Keep callers from mutating the shared template.
        return deepcopy(list(self._static_goals))

    def dataset_digest(self) -> str:
        """Bind external, non-Git dataset bytes required by TaskSnapshot."""
        digest = hashlib.sha256()
        for name in self._ASSET_NAMES:
            digest.update(name.encode("utf-8"))
            with (self._assets.data_dir / name).open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        return digest.hexdigest()

    def _ensure_static_server(self) -> None:
        if self._static_server is not None:
            return
        with self._cache_lock:
            if self._static_server is not None:
                return
            environment = create_text_environment(
                self._assets,
                seed=self._seed,
                num_products=None,
                human_goals=0,
            )
            goal_count = len(environment.server.goals)
            if self._max_case_index >= goal_count:
                environment.close()
                raise WebShopAdapterError(
                    f"WebShop case index {self._max_case_index} exceeds catalog size {goal_count}"
                )
            self._static_server = environment.server
            self._static_goals = tuple(environment.server.goals)
            environment.close()

    def _fresh_server(self) -> Any:
        self._ensure_static_server()
        static_server = self._static_server
        if static_server is None:
            raise WebShopAdapterError("WebShop static server was not initialized")
        server = copy(static_server)
        # Upstream only mutates session state and timing after construction.
        # Prices and catalog selection containers are cheap to isolate too;
        # the heavy normalized products and Lucene searcher remain shared.
        server.product_prices = dict(static_server.product_prices)
        server.goals = _CopyOnAccessGoals(self._static_goals)
        server.weights = list(static_server.weights)
        server.cum_weights = list(static_server.cum_weights)
        server.user_sessions = {}
        server.search_time = 0
        server.render_time = 0
        server.sample_time = 0
        server.assigned_instruction_text = None
        return server

    def _create_environment(self) -> Any:
        self._ensure_static_server()
        return create_text_environment(
            self._assets,
            seed=self._seed,
            num_products=None,
            human_goals=0,
            server=self._fresh_server(),
        )

    def open_session(self, case: WebShopCase) -> WebShopSession:
        if case not in self._cases:
            raise WebShopAdapterError(f"unknown WebShop case: {case.case_id!r}")
        return _OfficialSession(self._create_environment(), case)
