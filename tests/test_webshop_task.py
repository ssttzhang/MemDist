"""WebShop action/session protocol tests without external repository dependencies."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import memrl.tasks.webshop as webshop_module
from memrl.tasks.webshop import (
    OfficialWebShopBackend,
    WebShopActionError,
    WebShopAdapterError,
    WebShopAvailableActions,
    WebShopCase,
    _OfficialSession,
    decode_react_action,
    decode_webshop_action,
    make_case,
    retrieval_query,
)


def test_seed_xml_contract_matches_webshop_projection_shape() -> None:
    actions = {"has_search_bar": True, "clickables": ["item 1"]}
    assert decode_webshop_action(
        "<think>Search first.</think><action>search[red mug]</action>",
        prompt_contract="seed_xml_think_action_v1",
        available_actions=actions,
    ) == "search[red mug]"
    with pytest.raises(WebShopActionError):
        decode_webshop_action(
            "Thought: Search first.\nAction: search[red mug]",
            prompt_contract="seed_xml_think_action_v1",
            available_actions=actions,
        )


@pytest.mark.parametrize(
    "response",
    [
        "<action>search[red mug]</action>",
        "<think>Search first.</think><action>search[red mug]</action>",
        "I should search first.\n<action>search[red mug]</action>",
    ],
)
def test_seed_xml_action_contract_matches_require_think_false(
    response: str,
) -> None:
    assert decode_webshop_action(
        response,
        prompt_contract="seed_xml_action_v1",
        available_actions={"has_search_bar": True, "clickables": []},
    ) == "search[red mug]"


@pytest.mark.parametrize(
    "response",
    [
        "search[red mug]",
        "<action>search[red mug]",
        "<action>先搜索 red mug</action>",
    ],
)
def test_seed_xml_action_contract_rejects_malformed_projection(response: str) -> None:
    with pytest.raises(WebShopActionError):
        decode_webshop_action(
            response,
            prompt_contract="seed_xml_action_v1",
            available_actions={"has_search_bar": True, "clickables": []},
        )


def test_react_decoder_requires_plain_two_line_thought_action() -> None:
    available = WebShopAvailableActions(
        has_search_bar=True,
        clickables=["item 1", "back to search"],
    )
    assert (
        decode_react_action(
            "Thought: Find the requested mug.\nAction: SEARCH[ Red   Mug ]",
            available_actions=available,
        )
        == "search[red mug]"
    )
    assert (
        decode_react_action(
            "Thought: Open the result.\nAction: click[ITEM 1]",
            available_actions=available,
        )
        == "click[item 1]"
    )


def test_concise_native_thinking_contract_uses_strict_visible_action() -> None:
    actions = {"has_search_bar": True, "clickables": []}
    assert decode_webshop_action(
        "Thought: Search by the requested attributes.\nAction: search[red mug]",
        prompt_contract="concise_native_thinking_action_v1",
        available_actions=actions,
    ) == "search[red mug]"
    with pytest.raises(WebShopActionError):
        decode_webshop_action(
            "I should search.\nAction: search[red mug]",
            prompt_contract="concise_native_thinking_action_v1",
            available_actions=actions,
        )


@pytest.mark.parametrize(
    "response",
    [
        "Action: search[mug]",
        "Thought: search",
        "Thought: search\nAction: search[mug]\nextra",
        "Thought: search\nAction: search[mug]\nAction: click[item 1]",
        "<think>search</think><action>search[mug]</action>",
        "Thought:\nAction: search[mug]",
    ],
)
def test_react_decoder_rejects_xml_ambiguous_or_incomplete_output(response: str) -> None:
    with pytest.raises(WebShopActionError):
        decode_react_action(response)


def test_react_decoder_enforces_current_page_actions() -> None:
    result_page = WebShopAvailableActions(has_search_bar=False, clickables=["item 1"])
    with pytest.raises(WebShopActionError, match="search is unavailable"):
        decode_react_action("Thought: Search.\nAction: search[mug]", available_actions=result_page)
    with pytest.raises(WebShopActionError, match="target is unavailable"):
        decode_react_action("Thought: Open.\nAction: click[item 2]", available_actions=result_page)


def test_query_contains_goal_and_complete_initial_visible_observation() -> None:
    observation = "WebShop [SEP] Instruction: [SEP] Find a red mug [SEP] Search"
    value = json.loads(retrieval_query("Find a red mug", observation))
    assert value == {
        "schema": "webshop_retrieval_query/v1",
        "task_family": "shopping",
        "goal": "Find a red mug",
        "visible_observation": observation,
    }


def test_case_identity_uses_seed_split_indices() -> None:
    assert make_case(0).case_id == "webshop:test:000000"
    assert make_case(499).split == "test"
    assert make_case(500).case_id == "webshop:train:000500"


def test_case_identity_accepts_the_fixed_three_way_split() -> None:
    assert make_case(42, split="train").case_id == "webshop:train:000042"
    assert make_case(42, split="valid").case_id == "webshop:valid:000042"
    assert make_case(42, split="test").case_id == "webshop:test:000042"


class _AutoResetEnvironment:
    """Mimic upstream: terminal observation is returned, then state auto-resets."""

    def __init__(self, reward: float = 1.0) -> None:
        self.reward = reward
        self.page = "search"
        self.instruction_text = "Find a red mug"
        self.reset_calls = 0
        self.closed = False

    def reset(self, *, session: int):  # type: ignore[no-untyped-def]
        assert session == 0
        self.reset_calls += 1
        self.page = "search"
        return "Instruction: Find a red mug [SEP] Search", None

    def get_available_actions(self):  # type: ignore[no-untyped-def]
        if self.page == "search":
            return {"has_search_bar": True, "clickables": ["search"]}
        if self.page == "results":
            return {"has_search_bar": False, "clickables": ["item 1"]}
        return {"has_search_bar": False, "clickables": ["buy now"]}

    def step(self, action: str):  # type: ignore[no-untyped-def]
        if self.page == "search":
            assert action == "search[red mug]"
            self.page = "results"
            return "Results [SEP] item 1", 0.0, False, None
        if self.page == "results":
            assert action == "click[item 1]"
            terminal_observation = "Your score (min 0.0, max 1.0): 1.0"
            self.page = "search"  # upstream does this after capturing terminal observation
            return terminal_observation, self.reward, True, None
        raise AssertionError("unexpected fake state")

    def close(self) -> None:
        self.closed = True


def _case() -> WebShopCase:
    return WebShopCase(case_id="webshop:test:000000", split="test", goal_index=0)


def test_session_hides_done_time_auto_reset_and_requires_new_session() -> None:
    raw = _AutoResetEnvironment()
    session = _OfficialSession(raw, _case())
    reset = session.reset()
    assert reset.available_actions.has_search_bar
    assert "search" not in reset.available_actions.clickables
    search = session.step("search[red mug]")
    assert not search.done and search.available_actions.clickables == ["item 1"]
    terminal = session.step("click[item 1]")
    assert terminal.done and terminal.success and terminal.reward == 1.0
    assert terminal.available_actions == WebShopAvailableActions()
    assert raw.page == "search"
    with pytest.raises(WebShopAdapterError, match="auto-reset is hidden"):
        session.step("search[another task]")
    session.close()
    assert raw.closed


def test_session_strips_upstream_instruction_presentation_label() -> None:
    raw = _AutoResetEnvironment()
    raw.instruction_text = "Instruction: Find a red mug"
    session = _OfficialSession(raw, _case())
    assert session.reset().goal == "Find a red mug"
    session.close()


def test_official_backend_uses_built_in_runtime_and_isolates_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset_root = tmp_path / "assets"
    data_root = asset_root / "data"
    index_root = asset_root / "search_engine" / "indexes"
    data_root.mkdir(parents=True)
    index_root.mkdir(parents=True)
    (index_root / "segments_1").write_bytes(b"index")
    for name in OfficialWebShopBackend._ASSET_NAMES:
        (data_root / name).write_text("{}", encoding="utf-8")

    captured: dict[str, object] = {}
    created_servers = 0
    created_environments: list[FakeEnvironment] = []

    class FakeEnvironment:
        def __init__(self, *, server: object) -> None:
            self.server = server
            self.closed = False
            created_environments.append(self)

        def close(self) -> None:
            self.closed = True

    def create_environment(
        assets: object,
        *,
        seed: int,
        num_products: int | None,
        human_goals: int,
        server: object | None = None,
    ) -> FakeEnvironment:
        del assets
        nonlocal created_servers
        captured.update(
            seed=seed,
            num_products=num_products,
            human_goals=human_goals,
        )
        if server is None:
            created_servers += 1
            server = SimpleNamespace(
                all_products=[{"asin": "A"}],
                product_item_dict={"A": {"asin": "A"}},
                product_prices={"A": 1.0},
                search_engine=object(),
                goals=[{"instruction_text": f"goal {index}"} for index in range(508)],
                weights=[1] * 508,
                cum_weights=list(range(509)),
                user_sessions={"template": {}},
                search_time=1,
                render_time=2,
                sample_time=3,
                assigned_instruction_text="template",
            )
        return FakeEnvironment(server=server)

    monkeypatch.setattr(webshop_module, "create_text_environment", create_environment)

    backend = OfficialWebShopBackend(asset_root, case_indices=[0, 507])
    assert len(backend.catalog_goals()) == 508
    first_environment = backend._create_environment()
    second_environment = backend._create_environment()
    assert first_environment.server.goals
    assert captured["human_goals"] == 0
    assert created_servers == 1
    assert len(created_environments) == 3  # one template plus two live environments
    assert first_environment.server is not second_environment.server
    assert first_environment.server.user_sessions is not second_environment.server.user_sessions
    assert first_environment.server.product_prices is not second_environment.server.product_prices
    assert first_environment.server.search_engine is second_environment.server.search_engine
    assert first_environment.server.all_products is second_environment.server.all_products
    first_environment.server.user_sessions["only-first"] = {}
    first_environment.server.product_prices["A"] = 99.0
    first_goal = first_environment.server.goals[0]
    assert isinstance(first_goal, dict)
    first_goal["instruction_text"] = "mutated"
    assert "only-first" not in second_environment.server.user_sessions
    assert second_environment.server.product_prices["A"] == 1.0
    assert second_environment.server.goals[0]["instruction_text"] == "goal 0"
    catalog = backend.catalog_goals()
    assert isinstance(catalog[0], dict)
    catalog[0]["instruction_text"] = "caller mutation"
    assert backend.catalog_goals()[0]["instruction_text"] == "goal 0"

    fixed = OfficialWebShopBackend(
        asset_root,
        case_indices=[0, 507],
        case_splits={0: "valid", 507: "train"},
    )
    assert [(case.goal_index, case.split) for case in fixed.list_cases()] == [
        (0, "valid"),
        (507, "train"),
    ]

    out_of_range = OfficialWebShopBackend(asset_root, case_indices=[508])
    with pytest.raises(WebShopAdapterError, match="exceeds catalog size 508"):
        out_of_range._create_environment()


def test_partial_terminal_task_score_is_not_success() -> None:
    session = _OfficialSession(_AutoResetEnvironment(reward=0.8), _case())
    session.reset()
    session.step("search[red mug]")
    terminal = session.step("click[item 1]")
    assert terminal.done
    assert terminal.task_score == 0.8
    assert terminal.reward == 0.8
    assert not terminal.success


def test_task_score_never_overrides_raw_reward_success() -> None:
    raw = _AutoResetEnvironment(reward=0.4)

    def rewritten_step(action: str):  # type: ignore[no-untyped-def]
        observation, _reward, done, info = _AutoResetEnvironment.step(raw, action)
        if done:
            info = {"task_score": 1.0}
        return observation, 0.4 if done else 0.0, done, info

    raw.step = rewritten_step  # type: ignore[method-assign]
    session = _OfficialSession(raw, _case())
    session.reset()
    session.step("search[red mug]")
    terminal = session.step("click[item 1]")
    assert terminal.reward == 0.4
    assert terminal.task_score == 1.0
    assert not terminal.success


def test_official_session_forwards_unknown_and_unavailable_actions_as_noops() -> None:
    class NoOpEnvironment(_AutoResetEnvironment):
        def __init__(self) -> None:
            super().__init__()
            self.actions: list[str] = []

        def step(self, action: str):  # type: ignore[no-untyped-def]
            self.actions.append(action)
            if action in {"foo", "click[not on this page]"}:
                return "Instruction: Find a red mug [SEP] Search", 0.0, False, None
            return super().step(action)

    raw = NoOpEnvironment()
    session = _OfficialSession(raw, _case())
    session.reset()
    first = session.step("foo")
    second = session.step("click[not on this page]")
    assert not first.done and not second.done
    assert raw.actions == ["foo", "click[not on this page]"]
