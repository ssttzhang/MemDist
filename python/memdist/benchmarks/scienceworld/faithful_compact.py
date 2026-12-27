"""Private, lossless display adapter; no storage, retrieval, or Q changes.

Only repeated presentation labels/explanations are shortened. Native outcome and
reuse guidance, all recorded strings, order, scores, flags, and reflection remain.
"""

from __future__ import annotations

import json
import re
from types import MethodType
from typing import Any, Mapping


def _native_renderer(payload: Mapping[str, Any], presentation: str) -> str:
    # Lazy import keeps this module importable in a stdlib-only CPU test process.
    from memdist.benchmarks.scienceworld.presentation import (
        render_evidence_full_memory, render_outcome_evidence_memory,
    )

    return {"evidence_full": render_evidence_full_memory,
            "outcome_evidence": render_outcome_evidence_memory}[presentation](payload)


def _number(value: float) -> str:
    return str(int(value)) if value.is_integer() else f"{value:.3f}".rstrip("0").rstrip(".")


def render_faithful_compact(payload: Mapping[str, Any], presentation="evidence_full") -> str:
    """Render every source field shown by the chosen native view, without cuts.

    The native renderer performs the established validation. The compact output
    retains its exact outcome/reuse/applicability header and reflection wording.
    """
    if presentation not in {"evidence_full", "outcome_evidence"}:
        raise ValueError(f"unsupported source presentation: {presentation}")
    native = _native_renderer(payload, presentation)
    episode = payload["grounded_episode"]
    heading = "SOURCE GOAL (complete recorded text):"
    if presentation == "outcome_evidence":
        header, separator, _ = native.partition("\n" + heading + "\n")
        if not separator:
            raise ValueError("native outcome_evidence source-goal heading unavailable")
        lines = [header, heading, episode["goal"],
                 "SOURCE INITIAL OBSERVATION (complete recorded text):",
                 episode["initial_observation"],
                 "SOURCE ACTION/RESULT EVIDENCE (complete and in original order):"]
    else:
        # Search after the complete source strings, so marker-like recorded text
        # cannot accidentally end the preserved native prefix early.
        goal_heading = "Historical goal (complete recorded text):\n"
        initial_heading = "\nHistorical initial observation (complete recorded text):\n"
        start = (native.index(goal_heading) + len(goal_heading) + len(episode["goal"])
                 + len(initial_heading) + len(episode["initial_observation"]))
        steps_heading = "\nRecorded steps (complete and in original order):"
        end = native.index(steps_heading, start) + len(steps_heading)
        lines = [native[:end]]
    transitions = episode["transitions"]
    if transitions:
        legend = (
            "Legend: A=source action; O=source result observation (both complete recorded text). "
            "score=native score /100; done/success=terminal flags. "
        )
        if presentation == "outcome_evidence":
            legend += (
            "Δ=change from prior recorded score: positive=local progress, not proof of a "
            "complete solution; negative=WARNING regression; zero=no score change. "
            "Δ=? means prior recorded score unavailable; no initial gain inferred. "
            "W=recorded observation contains warning/error wording; inspect it directly. "
            "U=terminal unsuccessful result."
            )
        else:
            legend += ("Δ=delta from previous recorded score; Δ=? means previous recorded "
                       "score unavailable; no initial gain inferred.")
        lines.append(legend)
    else:
        lines.append("No completed environment actions were recorded.")
    for index, row in enumerate(transitions, 1):
        result = row["result"]
        score = float(result["task_score"])
        delta = "?" if index == 1 else _number(
            score - float(transitions[index - 2]["result"]["task_score"])
        )
        warnings = []
        if presentation == "outcome_evidence" and re.search(r"\b(?:invalid|error|cannot|failed|failure)\b|no known action matches that input",
                     result["observation"], re.IGNORECASE):
            warnings.append("W")
        if presentation == "outcome_evidence" and result["done"] and not result["success"]:
            warnings.append("U")
        flags = f"; warning={','.join(warnings)}" if warnings else ""
        lines.extend([
            f"Step {index}", "A:", (row["action"] if row["action"] else '"" [empty action; turn consumed]'), "O:", result["observation"],
            f"score={_number(score)}/100; Δ={delta}; "
            f"done={str(result['done']).lower()}; success={str(result['success']).lower()}{flags}.",
        ])
    reflection = payload["reflection"]
    reflection_heading = (
        "UNVERIFIED MODEL REFLECTION (complete recorded text; interpretation only, "
        "not environment evidence or a solved plan):"
        if presentation == "outcome_evidence" else
        "Model reflection (complete recorded text; unverified interpretation, not environment truth):"
    )
    if reflection["status"] == "complete":
        lines.extend([reflection_heading, reflection["text"]])
    else:
        lines.append(("UNVERIFIED MODEL REFLECTION" if presentation == "outcome_evidence"
                      else "Model reflection") + ": not run; no interpretation is available.")
    return "\n".join(lines)


def install_faithful_compact(profile: Any, presentation=None):
    """Patch only this profile's injector; return an idempotent restore function.

    Supports private drivers storing JSON in entry.text and native entries whose
    payload_ref is resolved by the injector's existing text source. Selection,
    token budgeting, other profiles and missing-entry behavior remain native.
    """
    injector = profile.injector
    if presentation is None:
        presentation = ("outcome_evidence" if "outcome_evidence" in
                        getattr(injector, "component_id", "") else "evidence_full")
    original = injector._entry_text
    had_override = "_entry_text" in vars(injector)
    previous_override = vars(injector).get("_entry_text")

    def entry_text(self, entries, memory_id):
        entry = entries.get(memory_id)
        if entry is None:
            return original(entries, memory_id)
        raw = getattr(entry, "text", None)
        if raw is None:
            raw = self._text_source.get(entry.payload_ref)
        return render_faithful_compact(json.loads(raw), presentation=presentation)

    installed = MethodType(entry_text, injector)
    injector._entry_text = installed

    def restore():
        if vars(injector).get("_entry_text") is installed:
            if had_override:
                injector._entry_text = previous_override
            else:
                del injector._entry_text

    return restore
