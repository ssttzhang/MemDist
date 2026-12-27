"""ScienceWorld-only projection of immutable episode Memory for injection."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Literal

from memrl.domain.memory import MemoryEntry
from memrl.memory.errors import MemoryPipelineError
from memrl.memory.injector import FixedTemplateInjector

_MEMORY_SCHEMA = "scienceworld_grounded_episode_memory/v1"
_VALID_TASK_STATUS = {"pass", "fail"}
_VALID_FAILURE_CLASS = {"success", "effective_failure"}
_ERROR_OBSERVATION = re.compile(r"\b(?:invalid|error|cannot|failed|failure)\b", re.IGNORECASE)
_OUTCOME_WARNING_OBSERVATION = re.compile(
    r"\b(?:invalid|error|cannot|failed|failure)\b|no known action matches that input",
    re.IGNORECASE,
)


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"ScienceWorld Memory requires non-empty {field}")
    return value.strip()


def _score(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"ScienceWorld Memory requires numeric {field}")
    score = float(value)
    if not math.isfinite(score) or not -100.0 <= score <= 100.0:
        raise ValueError(f"ScienceWorld Memory has invalid {field}")
    return score


def _brief(value: str, limit: int) -> str:
    compact = re.sub(r"\s+", " ", value).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "\u2026"


def _format_score(score: float) -> str:
    return str(int(score)) if score.is_integer() else f"{score:.3f}".rstrip("0").rstrip(".")



def _recorded_action(value, field):
    # Empty string is an explicit recorded command. Missing/non-text is corrupt.
    if not isinstance(value, str) or (value != "" and not value.strip()):
        raise ValueError(f"ScienceWorld Memory requires string {field}; explicit empty is permitted")
    return value

def _display_action(action):
    return action if action else '"" [empty action; turn consumed]'

def render_compact_memory(payload: Mapping[str, Any]) -> str:
    """Render grounded, bounded facts without changing the stored Memory payload."""
    if not isinstance(payload, Mapping) or payload.get("schema") != _MEMORY_SCHEMA:
        raise ValueError("compact ScienceWorld presentation requires the grounded episode schema")
    episode = payload.get("grounded_episode")
    if not isinstance(episode, Mapping):
        raise ValueError("ScienceWorld Memory requires grounded_episode")

    goal = _text(episode.get("goal"), "grounded_episode.goal")
    _text(episode.get("case_id"), "grounded_episode.case_id")
    _text(episode.get("initial_observation"), "grounded_episode.initial_observation")
    final_score = _score(episode.get("task_score"), "grounded_episode.task_score")
    normalized = episode.get("normalized_score")
    if isinstance(normalized, bool) or not isinstance(normalized, (int, float)):
        raise ValueError("ScienceWorld Memory requires numeric normalized_score")
    normalized_score = float(normalized)
    if not math.isfinite(normalized_score) or not math.isclose(
        normalized_score, final_score / 100.0, abs_tol=1e-9
    ):
        raise ValueError("ScienceWorld Memory normalized_score disagrees with native score")
    task_status = episode.get("task_status")
    failure_class = episode.get("failure_class")
    if task_status not in _VALID_TASK_STATUS or failure_class not in _VALID_FAILURE_CLASS:
        raise ValueError("ScienceWorld Memory has invalid outcome classification")
    is_full = math.isclose(final_score, 100.0, abs_tol=1e-9)
    if is_full != (task_status == "pass" and failure_class == "success"):
        raise ValueError("ScienceWorld Memory score and outcome classification disagree")
    outcome_label = "full" if is_full else ("fail" if final_score == -100.0 else "partial")

    raw_transitions = episode.get("transitions")
    if not isinstance(raw_transitions, list):
        raise ValueError("ScienceWorld Memory requires a transition list")
    transitions: list[tuple[str, str, float, bool, bool]] = []
    for index, row in enumerate(raw_transitions, 1):
        if not isinstance(row, Mapping) or not isinstance(row.get("result"), Mapping):
            raise ValueError(f"ScienceWorld Memory transition {index} is malformed")
        result = row["result"]
        action = _recorded_action(row.get("action"), f"transition {index} action")
        observation = _text(result.get("observation"), f"transition {index} observation")
        score = _score(result.get("task_score"), f"transition {index} task_score")
        done, success = result.get("done"), result.get("success")
        if not isinstance(done, bool) or not isinstance(success, bool):
            raise ValueError(f"ScienceWorld Memory transition {index} lacks terminal flags")
        if success and (not done or score != 100.0):
            raise ValueError(f"ScienceWorld Memory transition {index} has inconsistent success")
        transitions.append((action, observation, score, done, success))
    if transitions and not math.isclose(transitions[-1][2], final_score, abs_tol=1e-9):
        raise ValueError("ScienceWorld Memory final transition score disagrees with outcome")

    lines = [
        "Historical ScienceWorld experience (recorded evidence, not current state).",
        "Historical objects and conditions may not match the current episode.",
        f"Historical goal: {_brief(goal, 240)}",
        (
            f"Historical outcome: {outcome_label}; native score={_format_score(final_score)}/100; "
            f"task_status={task_status}; failure_class={failure_class}."
        ),
    ]
    if final_score == -100.0:
        lines.append("Warning: this historical episode ended at the native failure score -100.")
    if transitions:
        ordered_actions: list[str] = []
        start = 0
        while start < len(transitions):
            end = start + 1
            while end < len(transitions) and transitions[end][0] == transitions[start][0]:
                end += 1
            step_label = str(start + 1) if end == start + 1 else f"{start + 1}-{end}"
            repeated = "" if end == start + 1 else f" (repeated {end - start}x)"
            ordered_actions.append(f"{step_label}. {_brief(_display_action(transitions[start][0]), 80)!r}{repeated}")
            start = end
        lines.append(
            "Recorded action order (historical evidence, not a current recommendation): "
            + " -> ".join(ordered_actions)
        )
    lines.append("Selected recorded steps:")

    if not transitions:
        lines.append("- No completed environment actions were recorded.")
    else:
        selected: set[int] = {0, len(transitions) - 1}
        for index, (_, observation, score, done, success) in enumerate(transitions):
            if index and score != transitions[index - 1][2]:
                selected.add(index)
            if done or success or _ERROR_OBSERVATION.search(observation):
                selected.add(index)
        previous_selected = -1
        for index in sorted(selected):
            omitted = index - previous_selected - 1
            if omitted:
                lines.append(f"- {omitted} intervening recorded no-score-change step(s) omitted.")
            action, observation, score, done, success = transitions[index]
            if index == 0:
                change = "previous score unavailable; no initial gain inferred"
            else:
                delta = score - transitions[index - 1][2]
                if delta > 0:
                    change = f"progress +{_format_score(delta)} from the prior recorded step"
                elif delta < 0:
                    change = f"regression {_format_score(delta)} from the prior recorded step"
                else:
                    change = "no score change from the prior recorded step"
            terminal = "; terminal=true" if done else ""
            if done:
                terminal += f"; success={str(success).lower()}"
            lines.append(
                f"- Step {index + 1}: action={_brief(_display_action(action), 100)!r}; "
                f"observed={_brief(observation, 180)!r}; score={_format_score(score)} "
                f"({change}){terminal}."
            )
            previous_selected = index

    reflection = payload.get("reflection")
    if not isinstance(reflection, Mapping):
        raise ValueError("ScienceWorld Memory requires reflection status")
    reflection_status = reflection.get("status")
    if reflection_status == "complete":
        reflection_text = _text(reflection.get("text"), "reflection.text")
        lines.append(
            "Model reflection (shortened; unverified interpretation, not environment truth): "
            + _brief(reflection_text, 220)
        )
    elif reflection_status != "not_run":
        raise ValueError("ScienceWorld Memory has invalid reflection status")
    return "\n".join(lines)


def _preserved_text(value: Any, field: str) -> str:
    """Validate text without changing the recorded evidence bytes."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"ScienceWorld Memory requires non-empty {field}")
    return value


def render_evidence_full_memory(payload: Mapping[str, Any]) -> str:
    """Render every recorded evidence field in order, without local truncation."""
    # Keep the compact renderer's strict schema, score, outcome, transition, and
    # reflection validation as the single compatibility check for both projections.
    render_compact_memory(payload)

    episode = payload["grounded_episode"]
    assert isinstance(episode, Mapping)  # established by validation above
    goal = _preserved_text(episode.get("goal"), "grounded_episode.goal")
    initial = _preserved_text(
        episode.get("initial_observation"), "grounded_episode.initial_observation"
    )
    final_score = float(episode["task_score"])
    task_status = str(episode["task_status"])
    failure_class = str(episode["failure_class"])
    transitions = episode["transitions"]
    assert isinstance(transitions, list)
    if transitions:
        final_result = transitions[-1]["result"]
        final_done = str(final_result["done"]).lower()
        final_success = str(final_result["success"]).lower()
    else:
        final_done = "unknown (no recorded environment step)"
        final_success = "unknown (no recorded environment step)"

    is_full = math.isclose(final_score, 100.0, abs_tol=1e-9)
    outcome_label = "full" if is_full else ("fail" if final_score == -100.0 else "partial")
    lines = [
        (
            "Historical ScienceWorld evidence (recorded history, not current state or a "
            "current recommendation)."
        ),
        (
            "Rebind all objects, locations, colors, thresholds, and conditions from the current "
            "goal and current observations; historical bindings may not apply."
        ),
        "Historical goal (complete recorded text):",
        goal,
        "Historical initial observation (complete recorded text):",
        initial,
        (
            f"Historical final outcome: {outcome_label}; native score="
            f"{_format_score(final_score)}/100; task_status={task_status}; "
            f"failure_class={failure_class}; done={final_done}; success={final_success}."
        ),
    ]
    if not is_full:
        lines.append("This is a partial or failed historical episode, not a success template.")
    lines.append("Recorded steps (complete and in original order):")

    if not transitions:
        lines.append("No completed environment actions were recorded.")
    for index, row in enumerate(transitions, 1):
        assert isinstance(row, Mapping)
        result = row["result"]
        assert isinstance(result, Mapping)
        action = _recorded_action(row.get("action"), f"transition {index} action")
        observation = _preserved_text(result.get("observation"), f"transition {index} observation")
        score = float(result["task_score"])
        if index == 1:
            change = "previous recorded score unavailable; no initial gain inferred"
        else:
            prior_result = transitions[index - 2]["result"]
            delta = score - float(prior_result["task_score"])
            change = f"delta from previous recorded score={_format_score(delta)}"
        lines.extend(
            [
                f"Step {index}",
                "Historical action (complete recorded text):",
                _display_action(action),
                "Historical observation (complete recorded text):",
                observation,
                f"Native score: {_format_score(score)}/100 ({change}).",
                (
                    f"Terminal flags: done={str(result['done']).lower()}; "
                    f"success={str(result['success']).lower()}."
                ),
            ]
        )

    reflection = payload["reflection"]
    assert isinstance(reflection, Mapping)
    if reflection["status"] == "complete":
        reflection_text = _preserved_text(reflection.get("text"), "reflection.text")
        lines.extend(
            [
                (
                    "Model reflection (complete recorded text; unverified interpretation, "
                    "not environment truth):"
                ),
                reflection_text,
            ]
        )
    else:
        lines.append("Model reflection: not run; no interpretation is available.")
    return "\n".join(lines)


def render_outcome_evidence_memory(payload: Mapping[str, Any]) -> str:
    """Render complete source evidence with its outcome and reuse boundary first.

    This projection deliberately distinguishes a terminally verified success from
    partial progress and failure evidence.  It does not alter, summarize, or
    supplement the stored episode; in particular, model reflection remains an
    explicitly unverified interpretation.
    """
    # Reuse the established strict payload validation.  Calling the renderer is
    # intentional: it keeps this opt-in projection compatible with evidence_full
    # without introducing a second schema or accepting evidence that it rejects.
    render_evidence_full_memory(payload)

    episode = payload["grounded_episode"]
    assert isinstance(episode, Mapping)
    goal = _preserved_text(episode.get("goal"), "grounded_episode.goal")
    initial = _preserved_text(
        episode.get("initial_observation"), "grounded_episode.initial_observation"
    )
    final_score = float(episode["task_score"])
    task_status = str(episode["task_status"])
    failure_class = str(episode["failure_class"])
    transitions = episode["transitions"]
    assert isinstance(transitions, list)

    final_done = bool(transitions and transitions[-1]["result"]["done"])
    final_success = bool(transitions and transitions[-1]["result"]["success"])
    verified_success = (
        math.isclose(final_score, 100.0, abs_tol=1e-9)
        and task_status == "pass"
        and failure_class == "success"
        and final_done
        and final_success
    )
    if verified_success:
        outcome_heading = "VERIFIED SUCCESS PROCEDURE"
        reuse_rule = (
            "The recorded sequence is a solved source episode. It is usable only after the "
            "current goal and current observations verify that each relevant object, state, "
            "precondition, and action consequence applies to the current target."
        )
    elif math.isclose(final_score, -100.0, abs_tol=1e-9):
        outcome_heading = "FAILURE WARNING — DO NOT USE THE RECORDED SEQUENCE AS A PLAN"
        reuse_rule = (
            "This source episode ended at the native failure score. Do not recommend or replay "
            "its action sequence as a solution; individual observations may only be used as "
            "warnings after verification against the current goal and current observations."
        )
    elif math.isclose(final_score, 100.0, abs_tol=1e-9):
        outcome_heading = "UNVERIFIED SUCCESS RECORD — NOT A VERIFIED SOLVED PROCEDURE"
        reuse_rule = (
            "The stored outcome reports full score, but the recorded terminal step does not "
            "verify done=true and success=true. Do not present the sequence as a solved plan."
        )
    else:
        outcome_heading = "PARTIAL PROGRESS EVIDENCE — NOT A COMPLETE SOLUTION"
        reuse_rule = (
            "Positive score changes are local historical progress only. Do not recommend the "
            "full recorded sequence as a solution; reuse an individual fact or action rationale "
            "only after verifying it from the current goal and current observations."
        )

    final_done_text = str(final_done).lower() if transitions else "unknown (no recorded step)"
    final_success_text = (
        str(final_success).lower() if transitions else "unknown (no recorded step)"
    )
    lines = [
        f"SOURCE OUTCOME: {outcome_heading}",
        (
            f"Final native score={_format_score(final_score)}/100; "
            f"task_status={task_status}; failure_class={failure_class}; "
            f"done={final_done_text}; success={final_success_text}."
        ),
        f"Reuse boundary: {reuse_rule}",
        (
            "Current-target applicability is unverified. Compare the complete source goal and "
            "source initial observation below with the current goal and current observations; "
            "differences require fresh grounding, not copied source bindings."
        ),
        (
            "When using verified source evidence, state the relevant fact and action rationale "
            "directly. Do not cite a Memory number or ask the reader to inspect hidden history. "
            "Do not manufacture missing facts or treat local progress as complete success."
        ),
        "SOURCE GOAL (complete recorded text):",
        goal,
        "SOURCE INITIAL OBSERVATION (complete recorded text):",
        initial,
        "SOURCE ACTION/RESULT EVIDENCE (complete and in original order):",
    ]

    if not transitions:
        lines.append("No completed environment actions were recorded.")
    for index, row in enumerate(transitions, 1):
        assert isinstance(row, Mapping)
        result = row["result"]
        assert isinstance(result, Mapping)
        action = _recorded_action(row.get("action"), f"transition {index} action")
        observation = _preserved_text(result.get("observation"), f"transition {index} observation")
        score = float(result["task_score"])
        if index == 1:
            effect = "prior recorded score unavailable; no initial gain inferred"
        else:
            prior_result = transitions[index - 2]["result"]
            delta = score - float(prior_result["task_score"])
            if delta > 0:
                effect = (
                    f"local progress +{_format_score(delta)} from the prior recorded step; "
                    "not proof of a complete solution"
                )
            elif delta < 0:
                effect = f"WARNING: regression {_format_score(delta)} from the prior recorded step"
            else:
                effect = "no score change from the prior recorded step"
        warnings: list[str] = []
        if _OUTCOME_WARNING_OBSERVATION.search(observation):
            warnings.append(
                "the recorded observation contains warning/error wording; inspect it directly"
            )
        if result["done"] and not result["success"]:
            warnings.append("terminal unsuccessful result")
        lines.extend(
            [
                f"Step {index}",
                "Source action (complete recorded text):",
                _display_action(action),
                "Source result observation (complete recorded text):",
                observation,
                f"Native score: {_format_score(score)}/100 ({effect}).",
                (
                    f"Terminal flags: done={str(result['done']).lower()}; "
                    f"success={str(result['success']).lower()}."
                ),
            ]
        )
        if warnings:
            lines.append("Step warning: " + "; ".join(warnings) + ".")

    reflection = payload["reflection"]
    assert isinstance(reflection, Mapping)
    if reflection["status"] == "complete":
        reflection_text = _preserved_text(reflection.get("text"), "reflection.text")
        lines.extend(
            [
                (
                    "UNVERIFIED MODEL REFLECTION (complete recorded text; interpretation only, "
                    "not environment evidence or a solved plan):"
                ),
                reflection_text,
            ]
        )
    else:
        lines.append("UNVERIFIED MODEL REFLECTION: not run; no interpretation is available.")
    return "\n".join(lines)


class ScienceWorldCompactMemoryInjector(FixedTemplateInjector):
    """Change presentation only, retaining stock selection and token budgeting."""

    component_id = "scienceworld_compact_memory_injector_v1"

    def _entry_text(self, entries: Mapping[str, MemoryEntry], memory_id: str) -> str:
        entry = entries.get(memory_id)
        if entry is None:
            return super()._entry_text(entries, memory_id)
        try:
            payload = json.loads(self._text_source.get(entry.payload_ref))
            return render_compact_memory(payload)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as error:
            raise MemoryPipelineError(
                f"invalid ScienceWorld Memory payload for {memory_id}: {error}"
            ) from error


class ScienceWorldEvidenceFullMemoryInjector(FixedTemplateInjector):
    """Present complete payload evidence while retaining stock selection and budgeting."""

    component_id = "scienceworld_evidence_full_memory_injector_v1"

    def _entry_text(self, entries: Mapping[str, MemoryEntry], memory_id: str) -> str:
        entry = entries.get(memory_id)
        if entry is None:
            return super()._entry_text(entries, memory_id)
        try:
            payload = json.loads(self._text_source.get(entry.payload_ref))
            from .faithful_compact import render_faithful_compact
            return render_faithful_compact(payload)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as error:
            raise MemoryPipelineError(
                f"invalid ScienceWorld Memory payload for {memory_id}: {error}"
            ) from error


class ScienceWorldOutcomeEvidenceMemoryInjector(FixedTemplateInjector):
    """Present outcome-first complete evidence without changing stored Memory."""

    component_id = "scienceworld_outcome_evidence_memory_injector_v1"

    def _entry_text(self, entries: Mapping[str, MemoryEntry], memory_id: str) -> str:
        entry = entries.get(memory_id)
        if entry is None:
            return super()._entry_text(entries, memory_id)
        try:
            payload = json.loads(self._text_source.get(entry.payload_ref))
            return render_outcome_evidence_memory(payload)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as error:
            raise MemoryPipelineError(
                f"invalid ScienceWorld Memory payload for {memory_id}: {error}"
            ) from error


def project_scienceworld_memories(
    profile: Any,
    presentation: Literal["full", "compact", "evidence_full", "outcome_evidence"] = "full",
) -> Any:
    """Project an existing benchmark profile without changing any Memory identity."""
    if presentation == "full":
        return profile
    if presentation not in {"compact", "evidence_full", "outcome_evidence"}:
        raise ValueError(f"unknown ScienceWorld Memory presentation: {presentation}")
    injector = profile.injector
    expected_type = {
        "compact": ScienceWorldCompactMemoryInjector,
        "evidence_full": ScienceWorldEvidenceFullMemoryInjector,
        "outcome_evidence": ScienceWorldOutcomeEvidenceMemoryInjector,
    }[presentation]
    if not isinstance(injector, FixedTemplateInjector) or isinstance(injector, expected_type):
        return profile
    return replace(
        profile,
        injector=expected_type(
            text_source=injector._text_source,
            entry_source=injector._entry_source,
            tokenizer=injector._tokenizer,
            config=injector.config,
        ),
    )
