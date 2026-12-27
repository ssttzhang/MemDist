"""The six ALFWorld task families and their case identifiers."""

from __future__ import annotations

from typing import Literal

# Family order is part of the serialized plan.
SEALED_TASK_FAMILY_ORDER: tuple[str, ...] = (
    "pick_and_place",
    "look_at_obj",
    "pick_clean_then_place",
    "pick_heat_then_place",
    "pick_cool_then_place",
    "pick_two_obj",
)

#: The same six families sorted, for use where a canonical set is required.
#: :class:`memdist.contracts.BenchmarkIdentity` demands sorted families so that
#: two identities describing the same benchmark hash identically.
TASK_FAMILIES: tuple[str, ...] = tuple(sorted(SEALED_TASK_FAMILY_ORDER))

ALFWorldTaskFamily = Literal[
    "pick_and_place",
    "look_at_obj",
    "pick_clean_then_place",
    "pick_heat_then_place",
    "pick_cool_then_place",
    "pick_two_obj",
]

#: Prefix of an ALFWorld task identifier, mapped to its family.  Order matters
#: only for readability; the prefixes are mutually exclusive.
CASE_FAMILY_PREFIXES: tuple[tuple[str, ALFWorldTaskFamily], ...] = (
    ("pick_and_place_simple-", "pick_and_place"),
    ("look_at_obj_in_light-", "look_at_obj"),
    ("pick_clean_then_place_in_recep-", "pick_clean_then_place"),
    ("pick_heat_then_place_in_recep-", "pick_heat_then_place"),
    ("pick_cool_then_place_in_recep-", "pick_cool_then_place"),
    ("pick_two_obj_and_place-", "pick_two_obj"),
)

#: Case identifiers are ``alfworld:<split>:<task-name>/<trial>``.
CASE_ID_SEPARATOR = ":"
CASE_ID_PREFIX = "alfworld"


def task_family(case_id: str) -> ALFWorldTaskFamily:
    """Classify one ALFWorld case identifier into its task family.

    Raises rather than guessing, because a silently misclassified case would
    corrupt the family-stratified split counts that gate a campaign.
    """

    try:
        _, _, task_name = case_id.split(CASE_ID_SEPARATOR, 2)
    except ValueError as error:
        raise ValueError(f"malformed ALFWorld case ID: {case_id!r}") from error
    for prefix, family in CASE_FAMILY_PREFIXES:
        if task_name.startswith(prefix):
            return family
    raise ValueError(f"unsupported ALFWorld task family in case ID: {case_id!r}")
