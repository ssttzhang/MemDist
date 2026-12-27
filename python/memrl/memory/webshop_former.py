"""Deterministic whole-episode Memory Former for WebShop."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from contextlib import suppress
from typing import Any

from memrl.contracts.memory import (
    MemoryDraft,
    MemoryReflectionPrompt,
    MemoryReflectionResult,
    PipelineContext,
)
from memrl.contracts.runtime import RuntimeEvent, RuntimeEventKind
from memrl.domain.base import canonical_json
from memrl.domain.memory import MemoryKind
from memrl.domain.outcome import FailureClass, OutcomeObservation, TaskStatus
from memrl.memory.errors import FormingError
from memrl.tasks.webshop import (
    WEBSHOP_QUERY_SCHEMA,
    WebShopActionError,
    decode_webshop_action,
)
from memrl.tasks.webshop_engine import WEBSHOP_STEP_RESULT_SCHEMA

WEBSHOP_MEMORY_SCHEMA = "webshop_episode_memory/v2"
_MAX_RENDERABLE = 4_000
_MAX_OBSERVATION = 140
_MAX_ACTION = 160
_MAX_TRANSITIONS = 8
_MAX_REFLECTION = 4_000
_ASIN_CLICK = re.compile(r"^click\[([a-z0-9]{10})\]$", re.IGNORECASE)
_SEARCH_ACTION = re.compile(r"^search\[(.*)\]$", re.IGNORECASE | re.DOTALL)
_CLICK_ACTION = re.compile(r"^click\[(.*)\]$", re.IGNORECASE | re.DOTALL)
_PAGE_NUMBER = re.compile(r"\bpage\s+(\d+)\b", re.IGNORECASE)
_REFLECTION_SYSTEM = (
    "You analyze a completed WebShop shopping episode. The reported task score and "
    "termination are authoritative. Diagnose the concrete mistake and give a short, "
    "actionable next-attempt rule. Do not claim the failed action sequence was successful."
)


def _query_document(text: str) -> dict[str, str]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise FormingError("WebShop query must be canonical JSON") from exc
    expected = {"schema", "task_family", "goal", "visible_observation"}
    if not isinstance(value, dict) or value.get("schema") != WEBSHOP_QUERY_SCHEMA:
        raise FormingError("WebShop retrieval query schema mismatch")
    malformed = any(not isinstance(value.get(key), str) or not value.get(key) for key in expected)
    if set(value) != expected or malformed:
        raise FormingError("WebShop retrieval query fields are malformed")
    return {key: str(value[key]) for key in expected}


def _whole_episode(
    trajectory: Sequence[RuntimeEvent], *, prompt_contract: str
) -> list[dict[str, Any]]:
    latest_assistant = ""
    pending: dict[str, dict[str, Any]] = {}
    transitions: list[dict[str, Any]] = []
    for event in trajectory:
        if event.kind is RuntimeEventKind.MESSAGE:
            message = event.payload.get("message")
            if isinstance(message, dict) and message.get("role") == "assistant":
                content = message.get("content")
                if isinstance(content, str):
                    latest_assistant = content
        elif event.kind is RuntimeEventKind.TOOL_REQUEST:
            call_id = event.payload.get("call_id")
            arguments = event.payload.get("arguments")
            if (
                not isinstance(call_id, str)
                or event.payload.get("tool_name") != "webshop_step"
                or not isinstance(arguments, dict)
                or not isinstance(arguments.get("action"), str)
            ):
                raise FormingError("WebShop trajectory contains malformed step request")
            record = {
                "step": len(transitions) + 1,
                "assistant": latest_assistant,
                "action": arguments["action"],
                "strict_projection": False,
            }
            with suppress(WebShopActionError):
                record["strict_projection"] = (
                    decode_webshop_action(
                        latest_assistant,
                        prompt_contract=prompt_contract,
                    )
                    == arguments["action"]
                )
            transitions.append(record)
            pending[call_id] = record
        elif event.kind is RuntimeEventKind.TOOL_RESULT:
            call_id = event.payload.get("call_id")
            output = event.payload.get("output_text")
            if (
                not isinstance(call_id, str)
                or not isinstance(output, str)
                or call_id not in pending
            ):
                raise FormingError("WebShop step result has no matching request")
            try:
                step = json.loads(output)
            except json.JSONDecodeError as exc:
                raise FormingError("WebShop step result must be JSON") from exc
            if not isinstance(step, dict) or step.get("schema") != WEBSHOP_STEP_RESULT_SCHEMA:
                raise FormingError("WebShop step result schema mismatch")
            observation = step.get("observation")
            if not isinstance(observation, str):
                raise FormingError("WebShop step observation must be text")
            pending.pop(call_id).update(
                {
                    "observation": observation,
                    "reward": float(step.get("reward", 0.0)),
                    "task_score": float(step.get("task_score", 0.0)),
                    "done": bool(step.get("done", False)),
                    "success": bool(step.get("success", False)),
                }
            )
    if pending:
        raise FormingError(f"WebShop trajectory has unfinished steps: {sorted(pending)}")
    return transitions


def _termination_reason(trajectory: Sequence[RuntimeEvent]) -> str:
    for event in reversed(trajectory):
        if event.kind is not RuntimeEventKind.FINISHED:
            continue
        result = event.payload.get("result")
        if isinstance(result, dict) and isinstance(result.get("finish_reason"), str):
            return str(result["finish_reason"])
    raise FormingError("WebShop trajectory is missing its termination reason")


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 16].rstrip() + " ... [truncated]"


def _quoted_memory_text(text: str) -> str:
    """Render historical prose without priming the live two-line protocol."""
    collapsed = " ".join(text.split())
    collapsed = re.sub(r"(?i)\bthought\s*:", "historical reasoning —", collapsed)
    collapsed = re.sub(r"(?i)\baction\s*:", "historical operation —", collapsed)
    collapsed = re.sub(r"(?i)</?think\s*>", "", collapsed)
    collapsed = re.sub(r"(?i)</?action\s*>", "", collapsed)
    return collapsed.strip()


def _bounded_fallback_trace(transitions: Sequence[dict[str, Any]]) -> str:
    retained = list(transitions)
    omitted = 0
    if len(retained) > _MAX_TRANSITIONS:
        # Preserve a little search context, but reserve most of the renderable
        # budget for the terminal product/options/purchase sequence.  Cutting
        # the whole Memory from the right used to turn long successful episodes
        # into examples containing only their repetitive search prefix.
        leading = 2
        trailing = _MAX_TRANSITIONS - leading
        omitted = len(retained) - _MAX_TRANSITIONS
        retained = [*retained[:leading], *retained[-trailing:]]
    lines: list[str] = []
    for item in retained:
        result = _clip(
            _quoted_memory_text(str(item.get("observation", ""))),
            _MAX_OBSERVATION,
        )
        if item.get("strict_projection"):
            action = _clip(str(item["action"]), _MAX_ACTION)
            lines.append(f"Step {item['step']} chose `{action}`; resulting page: {result}")
        else:
            lines.append(
                f"{item['step']}. Malformed-response action omitted from reusable Memory.\n"
                f"   Result: {result}"
            )
    if omitted:
        lines.insert(2, f"... {omitted} repetitive/intermediate step(s) omitted ...")
    return "\n".join(lines) if lines else "No environment action was completed."


def _product_page_summary(observation: str) -> str:
    segments = [segment.strip() for segment in observation.split("[SEP]") if segment.strip()]
    for index, segment in enumerate(segments):
        if segment.lower().startswith("price:"):
            title = segments[index - 1] if index else "product"
            return _clip(f"{title}; {segment}", 300)
    return "product page opened"


def _render_success_trace(transitions: Sequence[dict[str, Any]]) -> str:
    """Project a success to its sufficient search and terminal purchase chain."""

    product_indices = [
        index
        for index, item in enumerate(transitions)
        if _ASIN_CLICK.fullmatch(str(item.get("action", "")))
    ]
    if not product_indices:
        return _bounded_fallback_trace(transitions)

    product_index = product_indices[-1]
    product = _ASIN_CLICK.fullmatch(str(transitions[product_index]["action"]))
    assert product is not None
    asin = product.group(1).lower()
    search_indices = [
        index
        for index, item in enumerate(transitions[:product_index])
        if str(item.get("action", "")).lower().startswith("search[")
    ]
    immediate_search = search_indices[-1] if search_indices else None
    sufficient_search = next(
        (
            index
            for index in search_indices
            if asin in str(transitions[index].get("observation", "")).lower()
        ),
        immediate_search,
    )
    retained_searches = tuple(
        dict.fromkeys(index for index in (sufficient_search, immediate_search) if index is not None)
    )

    lines: list[str] = []
    for index in retained_searches:
        role = "Earliest sufficient search" if index == sufficient_search else "Immediate search"
        action = _clip(str(transitions[index]["action"]), 500)
        lines.append(
            f"{role} (step {transitions[index]['step']}): `{action}`; "
            f"results exposed product `{asin}`."
        )

    prefix = transitions[:product_index]
    next_count = sum(str(item.get("action", "")).lower() == "click[next >]" for item in prefix)
    back_count = sum(
        str(item.get("action", "")).lower() == "click[back to search]" for item in prefix
    )
    pages = [
        int(match.group(1))
        for item in prefix
        if (match := _PAGE_NUMBER.search(str(item.get("observation", "")))) is not None
    ]
    omitted_searches = max(0, len(search_indices) - len(retained_searches))
    if omitted_searches or next_count or back_count:
        page_text = f", maximum page {max(pages)}" if pages else ""
        lines.append(
            "Compressed detour: "
            f"{omitted_searches} alternative search(es), {next_count} next-page action(s), "
            f"{back_count} return-to-search action(s){page_text}; no positive score."
        )

    for index, item in enumerate(transitions[product_index:], start=product_index):
        action = _clip(str(item.get("action", "")), _MAX_ACTION)
        step = item["step"]
        if index == product_index:
            result = _product_page_summary(str(item.get("observation", "")))
            lines.append(f"Step {step} opened `{action}`; {result}.")
        elif action.lower() == "click[buy now]":
            score = float(item.get("task_score", 0.0))
            lines.append(
                f"Step {step} chose `{action}`; purchase succeeded with score {score:.3f}."
            )
        else:
            lines.append(f"Step {step} selected `{action}`.")
    return "\n".join(lines)


def _retained_facts(items: Sequence[str], *, limit: int) -> tuple[list[str], int]:
    """Keep both early discovery and terminal behavior in a compact fact list."""

    if len(items) <= limit:
        return list(items), 0
    leading = limit // 2
    trailing = limit - leading
    return [*items[:leading], *items[-trailing:]], len(items) - limit


def _reported_number(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):.3f}"
    return "not recorded"


def _failed_terminal_context(transitions: Sequence[dict[str, Any]]) -> list[str]:
    if not transitions:
        return [
            "Terminal context: no environment transition or terminal page observation was "
            "recorded."
        ]
    terminal = transitions[-1]
    action = _clip(_quoted_memory_text(str(terminal.get("action", "not recorded"))), 180)
    observation = _clip(
        _quoted_memory_text(str(terminal.get("observation", "not recorded"))),
        420,
    )
    return [
        f"Terminal context (step {terminal.get('step', len(transitions))}): historical "
        f"environment action `{action}`.",
        f"Terminal page observation: {observation}",
        "Terminal reported result: "
        f"done={bool(terminal.get('done', False))}, "
        f"success={bool(terminal.get('success', False))}, "
        f"reward={_reported_number(terminal.get('reward'))}, "
        f"task_score={_reported_number(terminal.get('task_score'))}.",
    ]


def render_failed_memory_facts(payload: dict[str, Any]) -> str:
    """Render a failed WebShop payload using only recorded environment facts.

    This is intentionally a payload-only function so an immutable stored payload can be
    re-rendered in an isolated diagnostic snapshot. In particular, it never consumes model
    reflection or assistant reasoning, and a historical option-like click is not promoted to
    evidence that an attribute was correct or even available for every product.
    """

    query = payload.get("query")
    goal = query.get("goal") if isinstance(query, dict) else None
    goal_text = _clip(
        _quoted_memory_text(goal) if isinstance(goal, str) and goal else "not recorded",
        600,
    )
    termination = payload.get("termination_reason")
    termination_text = _clip(
        _quoted_memory_text(termination)
        if isinstance(termination, str) and termination
        else "not recorded",
        160,
    )
    raw_transitions = payload.get("transitions")
    transitions = (
        [item for item in raw_transitions if isinstance(item, dict)]
        if isinstance(raw_transitions, list)
        else []
    )

    fact_lines: list[str] = []
    selected_click_count = 0
    navigation_count = 0
    current_product: str | None = None
    for position, item in enumerate(transitions, start=1):
        step = item.get("step", position)
        raw_action = item.get("action")
        if not isinstance(raw_action, str):
            continue
        action = _quoted_memory_text(raw_action)
        if match := _SEARCH_ACTION.fullmatch(action):
            query_text = _clip(_quoted_memory_text(match.group(1)), 120)
            fact_lines.append(
                f"Historical search (step {step}): `{query_text}`."
            )
            continue
        if product := _ASIN_CLICK.fullmatch(action):
            current_product = product.group(1).lower()
            page_summary = _clip(
                _product_page_summary(str(item.get("observation", ""))),
                140,
            )
            fact_lines.append(
                f"Historical product click (step {step}): id `{current_product}`; "
                f"observed page summary: {page_summary}."
            )
            continue
        click = _CLICK_ACTION.fullmatch(action)
        if click is None:
            continue
        label = click.group(1).strip()
        normalized = label.lower()
        if normalized == "buy now":
            fact_lines.append(
                f"Historical purchase attempt (step {step}): reported done="
                f"{bool(item.get('done', False))}, success={bool(item.get('success', False))}, "
                f"reward={_reported_number(item.get('reward'))}, "
                f"task_score={_reported_number(item.get('task_score'))}."
            )
        elif normalized in {"next >", "< prev", "back to search"}:
            navigation_count += 1
        else:
            selected_click_count += 1
            product_context = (
                f" after product id `{current_product}`" if current_product is not None else ""
            )
            fact_lines.append(
                f"Historical selected click (step {step}){product_context}: "
                f"`{_clip(label, 100)}`."
            )

    if navigation_count:
        fact_lines.append(
            f"Historical navigation actions recorded (next/previous/back): {navigation_count}."
        )
    if selected_click_count:
        fact_lines.append(
            "Evidence boundary: a historical selected click records only what was clicked; it "
            "does not validate that label as a requested attribute or establish attribute truth."
        )
    if not fact_lines:
        fact_lines.append("Historical environment interaction facts: none recorded.")

    header_lines = [
        "FAILED WEBSHOP MEMORY — observed episode facts only",
        f"Shopping goal: {goal_text}",
        f"Task score: {_reported_number(payload.get('task_score'))}",
        f"Termination: {termination_text}",
        "Outcome boundary: this failed episode endorses no action sequence or causal diagnosis.",
        "Recorded historical interaction facts:",
    ]
    terminal_lines = _failed_terminal_context(transitions)
    prefix = "\n".join(header_lines) + "\n"
    terminal = "\n" + "\n".join(terminal_lines)
    retained_lines, initially_omitted = _retained_facts(fact_lines, limit=18)
    if initially_omitted:
        retained_lines.insert(
            len(retained_lines) // 3,
            f"... {initially_omitted} intermediate recorded fact line(s) omitted ...",
        )
    while len(prefix + "\n".join(retained_lines) + terminal) > _MAX_RENDERABLE:
        if len(retained_lines) <= 2:
            break
        # Preserve the first discovery fact and the complete terminal interaction chain.
        retained_lines.pop(1)
    return _clip(prefix + "\n".join(retained_lines) + terminal, _MAX_RENDERABLE)


class WebShopEvidenceFormer:
    """Create one searchable, bounded whole-episode Memory per usable episode."""

    component_id = "webshop_episode_memory_reflection_v1"
    reflection_prompt_id = "webshop_post_episode_reflection_v1"
    reflection_model_source = "experiment_model"
    reflection_failure_policy = "unreflected_fallback"

    def __init__(self, *, prompt_contract: str = "plain_thought_action_v1") -> None:
        self._prompt_contract = prompt_contract

    def form(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> list[MemoryDraft]:
        return self._form(trajectory, outcome, context, reflection=None)

    def reflection_prompt(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> MemoryReflectionPrompt:
        termination_reason = _termination_reason(trajectory)
        if termination_reason == "invalid_action_format":
            raise FormingError("invalid-format WebShop episodes do not form Memory")
        evidence = {
            "query": _query_document(context.query_text),
            "task_status": outcome.task_status.value,
            "failure_class": outcome.failure_class.value,
            "task_score": float(outcome.task_metrics.get("task_score", 0.0)),
            "termination_reason": termination_reason,
            "transitions": _whole_episode(
                trajectory,
                prompt_contract=self._prompt_contract,
            ),
        }
        return MemoryReflectionPrompt(
            system_prompt=_REFLECTION_SYSTEM,
            user_prompt=(
                "Reflect on this completed WebShop episode. Return three short sections: "
                "Progress Made, Failure Cause, Next Attempt. Base the diagnosis only on the "
                "episode evidence below.\n\nEPISODE EVIDENCE:\n" + canonical_json(evidence)
            ),
        )

    def form_reflected(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
        reflection: MemoryReflectionResult,
    ) -> list[MemoryDraft]:
        text = reflection.final_text.strip()
        if not text or len(text) > _MAX_REFLECTION:
            raise FormingError("WebShop reflection response is empty or too large")
        return self._form(trajectory, outcome, context, reflection=text)

    def _form(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
        *,
        reflection: str | None,
    ) -> list[MemoryDraft]:
        query = _query_document(context.query_text)
        termination_reason = _termination_reason(trajectory)
        if termination_reason == "invalid_action_format":
            return []
        transitions = _whole_episode(
            trajectory,
            prompt_contract=self._prompt_contract,
        )
        success = (
            outcome.task_status is TaskStatus.PASS and outcome.failure_class is FailureClass.SUCCESS
        )
        payload_data = {
            "schema": WEBSHOP_MEMORY_SCHEMA,
            "episode_id": context.episode_id,
            "query": query,
            "task_status": outcome.task_status.value,
            "failure_class": outcome.failure_class.value,
            "success": success,
            "task_score": outcome.task_metrics.get("task_score", 0.0),
            "termination_reason": termination_reason,
            "transitions": transitions,
            "evidence_refs": sorted(outcome.raw_artifact_hashes),
        }
        payload = canonical_json(payload_data)
        task_score = float(outcome.task_metrics.get("task_score", 0.0))
        if success:
            renderable = (
                "SUCCESSFUL WEBSHOP MEMORY — grounded example to adapt\n"
                f"Shopping goal: {_clip(query['goal'], 600)}\n"
                f"Task score: {task_score:.3f}\n"
                "Usage rule: Adapt an action only when the current page exposes the same "
                "action and the remaining goal attributes still match.\n"
                f"Successful grounded trace:\n{_render_success_trace(transitions)}"
            )
        else:
            # Reflection remains an audited runtime event, but failed reusable text is a
            # deterministic projection of the stored evidence payload only.
            renderable = render_failed_memory_facts(payload_data)
        renderable = _clip(renderable, _MAX_RENDERABLE)
        return [
            MemoryDraft(
                kind=MemoryKind.EPISODE.value,
                namespace=context.namespace,
                payload_text=payload,
                searchable_text=context.query_text,
                renderable_text=renderable,
            )
        ]
