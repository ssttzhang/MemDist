"""ScienceWorld-only parsing for one model-issued simulator command."""

from __future__ import annotations

import re

_ACTION_LABEL = re.compile(r"(?im)^[ \t]*Action[ \t]*:[ \t]*(.*)$")
_OBVIOUS_THOUGHT = re.compile(r"(?is)^(?:Thought\s*:|<think(?:\s|>))")

# These argument-free commands are confirmed by the repository's real
# ScienceWorld smoke/evidence.  Do not turn this into a guessed simulator
# grammar: every other command must use the explicit Action: protocol.
_CONFIRMED_BARE_COMMANDS = frozenset({"inventory", "look around"})


def parse_scienceworld_action(content: str) -> str | None:
    """Return one explicit command, or ``None`` for an ambiguous response.

    The normal protocol requires exactly one non-empty, single-line
    ``Action:`` field.  A deliberately narrow compatibility path accepts only
    confirmed argument-free native commands as a single bare line.  In
    particular, arbitrary one-line prose is never promoted to an environment
    action.
    """

    if not isinstance(content, str):
        return None

    matches = list(_ACTION_LABEL.finditer(content))
    if matches:
        if len(matches) != 1:
            return None
        matched = matches[0]
        # The protocol says to end with the Action line.  Reject a simulated
        # follow-up command/observation instead of silently executing the first
        # command from a model-authored multi-step transcript.
        if content[matched.end() :].strip():
            return None
        action = matched.group(1).strip()
        if not action or _OBVIOUS_THOUGHT.match(action):
            return None
        return action

    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if len(lines) != 1:
        return None
    bare = lines[0]
    if bare.casefold() not in _CONFIRMED_BARE_COMMANDS:
        return None
    return bare


__all__ = ["parse_scienceworld_action"]
