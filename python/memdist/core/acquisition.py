"""Success-only pass@k acquisition and trajectory-diversity diagnostics."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast

from memdist.contracts import MemoryAccess, RolloutPurpose
from memdist.sft.native import SuccessfulNativeTrajectory
from memdist.sft.records import FullTrajectorySFTRecord, policy_decision_messages

AcquisitionTrajectory = FullTrajectorySFTRecord | SuccessfulNativeTrajectory
TrajectoryDistance = Callable[[AcquisitionTrajectory, AcquisitionTrajectory], float]

_ACTION = re.compile(r"^Action:\s*(.+?)\s*$", re.IGNORECASE)
_XML_ACTION = re.compile(r"<action>\s*(.*?)\s*</action>", re.IGNORECASE | re.DOTALL)
_OBSERVATION = re.compile(
    r"current observation is:\s*(.*?)(?:\nYour admissible actions|\Z)",
    re.IGNORECASE | re.DOTALL,
)
_INSTANCE_NUMBER = re.compile(r"\b\d+\b")
_SPACE = re.compile(r"\s+")


class AttemptResult(Protocol):
    @property
    def trajectories(self) -> Sequence[object]: ...


class PassKSession(Protocol):
    def execute_attempts(
        self,
        backend: object,
        model_id: str,
        case_ids: tuple[str, ...],
        memory_access: MemoryAccess,
        purpose: RolloutPurpose,
        *,
        attempts: int,
        attempt_offset: int = 0,
        successful_only: bool = True,
    ) -> AttemptResult: ...


@dataclass(frozen=True)
class PassKPhase:
    attempt_offset: int
    attempts: int
    requested_case_ids: tuple[str, ...]
    successful_trajectories: tuple[AcquisitionTrajectory, ...]


@dataclass(frozen=True)
class PassKCheckpoint:
    attempt_milestone: int
    attempts_executed: int
    rollout_episodes: int
    successful_case_ids: tuple[str, ...]
    failed_case_ids: tuple[str, ...]
    selected_trajectories: tuple[AcquisitionTrajectory, ...]
    needs_more_case_ids: tuple[str, ...]


@dataclass(frozen=True)
class PassKAcquisition:
    requested_case_ids: tuple[str, ...]
    phases: tuple[PassKPhase, ...]
    successful_trajectories: tuple[AcquisitionTrajectory, ...]
    selected_trajectories: tuple[AcquisitionTrajectory, ...]
    successful_case_ids: tuple[str, ...]
    failed_case_ids: tuple[str, ...]
    initial_k_checkpoint: PassKCheckpoint


def _chunks(items: Sequence[str], size: int) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(items[index : index + size]) for index in range(0, len(items), size))


def acquire_successful_passk(
    session: PassKSession,
    *,
    model_id: str,
    case_ids: Sequence[str],
    initial_attempts: int = 5,
    max_attempts: int = 10,
    case_batch_size: int = 64,
    collect_all_successes: bool = True,
    target_diverse_per_case: int = 1,
    min_diverse_distance: float = 0.1,
    trajectory_distance: TrajectoryDistance | None = None,
) -> PassKAcquisition:
    """Collect pass@k successes in diagnostic or per-case adaptive mode.

    Every returned trajectory has ``outcome == 'pass'``.  Diagnostic mode
    retains every success to measure diversity.  Adaptive mode runs one attempt
    at a time and removes a case once it has enough action-diverse successes.
    A first success always counts, so diversity collection cannot displace
    coverage.  Every case remains bounded by ``max_attempts``.
    ``trajectory_distance`` can supply a benchmark's textual diversity metric;
    omitting it preserves the existing ALFWorld/WebShop action-sequence metric.
    """

    distance = _trajectory_distance if trajectory_distance is None else trajectory_distance
    requested = tuple(case_ids)
    distance = _trajectory_distance if trajectory_distance is None else trajectory_distance
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("pass@k acquisition requires non-empty unique case IDs")
    if initial_attempts < 1 or max_attempts < initial_attempts:
        raise ValueError("pass@k attempt milestones are invalid")
    if case_batch_size < 1:
        raise ValueError("case_batch_size must be positive")
    if target_diverse_per_case < 1:
        raise ValueError("target_diverse_per_case must be positive")
    if not 0.0 <= min_diverse_distance <= 1.0:
        raise ValueError("min_diverse_distance must be between zero and one")
    if collect_all_successes and target_diverse_per_case != 1:
        raise ValueError("diagnostic acquisition does not use an adaptive diversity target")

    phases: list[PassKPhase] = []
    requested_order = {case_id: index for index, case_id in enumerate(requested)}
    all_successes: list[AcquisitionTrajectory] = []
    solved: set[str] = set()
    selected_by_case: dict[str, list[AcquisitionTrajectory]] = {
        case_id: [] for case_id in requested
    }
    rollout_episodes = 0
    attempts_executed = 0
    initial_checkpoint: PassKCheckpoint | None = None

    def ordered_records(
        records: Sequence[AcquisitionTrajectory],
    ) -> tuple[AcquisitionTrajectory, ...]:
        return tuple(
            sorted(
                records,
                key=lambda record: (
                    requested_order[record.case_id],
                    record.source_run_id,
                    record.source_epoch_index,
                    record.source_episode_id,
                ),
            )
        )

    def selected_records() -> tuple[AcquisitionTrajectory, ...]:
        return ordered_records(
            tuple(record for case_id in requested for record in selected_by_case[case_id])
        )

    def needs_more() -> tuple[str, ...]:
        return tuple(
            case_id
            for case_id in requested
            if len(selected_by_case[case_id]) < target_diverse_per_case
        )

    def checkpoint(*, attempts: int) -> PassKCheckpoint:
        successful_cases = tuple(case_id for case_id in requested if case_id in solved)
        return PassKCheckpoint(
            attempt_milestone=initial_attempts,
            attempts_executed=attempts,
            rollout_episodes=rollout_episodes,
            successful_case_ids=successful_cases,
            failed_case_ids=tuple(case_id for case_id in requested if case_id not in solved),
            selected_trajectories=selected_records(),
            needs_more_case_ids=needs_more(),
        )

    def run_phase(cases: tuple[str, ...], *, attempts: int, offset: int) -> None:
        nonlocal rollout_episodes
        for batch in _chunks(cases, case_batch_size):
            result = session.execute_attempts(
                object(),
                model_id,
                batch,
                "read_only",
                "acquisition",
                attempts=attempts,
                attempt_offset=offset,
                successful_only=True,
            )
            trajectories = tuple(result.trajectories)
            if any(
                not isinstance(record, (FullTrajectorySFTRecord, SuccessfulNativeTrajectory))
                or record.outcome != "pass"
                for record in trajectories
            ):
                raise ValueError("pass@k execution returned a non-pass trajectory")
            trajectories = cast(tuple[AcquisitionTrajectory, ...], trajectories)
            unexpected = {record.case_id for record in trajectories} - set(batch)
            if unexpected:
                raise ValueError("pass@k execution returned an unrequested case")
            phases.append(
                PassKPhase(
                    attempt_offset=offset,
                    attempts=attempts,
                    requested_case_ids=batch,
                    successful_trajectories=trajectories,
                )
            )
            all_successes.extend(trajectories)
            rollout_episodes += len(batch) * attempts
            for record in trajectories:
                solved.add(record.case_id)
                selected = selected_by_case[record.case_id]
                if not selected or (
                    len(selected) < target_diverse_per_case
                    and min(distance(record, item) for item in selected) >= min_diverse_distance
                ):
                    selected.append(record)

    if collect_all_successes:
        run_phase(requested, attempts=initial_attempts, offset=0)
        attempts_executed = initial_attempts
        additional = max_attempts - initial_attempts
        successful_cases = tuple(case_id for case_id in requested if case_id in solved)
        initial_checkpoint = PassKCheckpoint(
            attempt_milestone=initial_attempts,
            attempts_executed=initial_attempts,
            rollout_episodes=rollout_episodes,
            successful_case_ids=successful_cases,
            failed_case_ids=tuple(case_id for case_id in requested if case_id not in solved),
            selected_trajectories=ordered_records(all_successes),
            needs_more_case_ids=requested if additional else (),
        )
        if additional:
            # The diagnostic arm deliberately samples every task through max_k.
            # This makes within-task diversity at K=5 and K=10 comparable.  The
            # adaptive arm below remains the cost-conscious, first-success path.
            run_phase(requested, attempts=additional, offset=initial_attempts)
            attempts_executed = max_attempts
    else:
        remaining = requested
        for attempt_offset in range(max_attempts):
            run_phase(remaining, attempts=1, offset=attempt_offset)
            attempts_executed = attempt_offset + 1
            remaining = needs_more()
            if attempts_executed == initial_attempts:
                initial_checkpoint = checkpoint(attempts=attempts_executed)
            if not remaining:
                break

    if initial_checkpoint is None:
        initial_checkpoint = checkpoint(attempts=attempts_executed)
    ordered = ordered_records(all_successes)
    successful_cases = tuple(case_id for case_id in requested if case_id in solved)
    failed_cases = tuple(case_id for case_id in requested if case_id not in solved)
    return PassKAcquisition(
        requested_case_ids=requested,
        phases=tuple(phases),
        successful_trajectories=ordered,
        selected_trajectories=selected_records() if not collect_all_successes else ordered,
        successful_case_ids=successful_cases,
        failed_case_ids=failed_cases,
        initial_k_checkpoint=initial_checkpoint,
    )


def normalized_action_sequence(
    record: AcquisitionTrajectory, *, structural: bool = False
) -> tuple[str, ...]:
    """Return policy actions, excluding free-form Thought text."""

    actions: list[str] = []
    targets = (
        tuple(
            (d.target.content or "")
            + (
                json.dumps([c.function.model_dump() for c in d.target.tool_calls], sort_keys=True)
                if d.target.tool_calls
                else ""
            )
            for d in record.decisions
        )
        if isinstance(record, SuccessfulNativeTrajectory)
        else tuple(d[-1].content or "" for d in policy_decision_messages(record))
    )
    for assistant in targets:
        xml_match = _XML_ACTION.search(assistant)
        action = (
            xml_match.group(1)
            if xml_match is not None
            else next(
                (
                    match.group(1)
                    for line in reversed(assistant.splitlines())
                    if (match := _ACTION.match(line.strip())) is not None
                ),
                assistant.strip(),
            )
        )
        normalized = _SPACE.sub(" ", action.lower()).strip()
        if structural:
            normalized = _INSTANCE_NUMBER.sub("<id>", normalized)
        actions.append(normalized)
    return tuple(actions)


def normalized_observation_sequence(record: AcquisitionTrajectory) -> tuple[str, ...]:
    """Extract the current environment observation from each online prompt."""

    observations: list[str] = []
    contexts = (
        tuple(
            "\n".join(m.content or "" for m in d.messages if m.role == "user")
            for d in record.decisions
        )
        if isinstance(record, SuccessfulNativeTrajectory)
        else tuple(d[0].content or "" for d in policy_decision_messages(record))
    )
    for user in contexts:
        match = _OBSERVATION.search(user)
        observation = match.group(1) if match is not None else user
        observations.append(_SPACE.sub(" ", observation.lower()).strip())
    return tuple(observations)


def _edit_distance(left: Sequence[object], right: Sequence[object]) -> int:
    previous = list(range(len(right) + 1))
    for left_index, left_item in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_item in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + int(left_item != right_item),
                )
            )
        previous = current
    return previous[-1]


def normalized_edit_distance(left: Sequence[object], right: Sequence[object]) -> float:
    scale = max(len(left), len(right), 1)
    return _edit_distance(left, right) / scale


def _shingles(actions: Sequence[str], size: int = 3) -> set[tuple[str, ...]]:
    if len(actions) < size:
        return {tuple(actions)} if actions else set()
    return {tuple(actions[index : index + size]) for index in range(len(actions) - size + 1)}


def ngram_jaccard(left: Sequence[str], right: Sequence[str], *, size: int = 3) -> float:
    left_set = _shingles(left, size)
    right_set = _shingles(right, size)
    if not left_set and not right_set:
        return 1.0
    return len(left_set & right_set) / len(left_set | right_set)


def _trajectory_distance(left: AcquisitionTrajectory, right: AcquisitionTrajectory) -> float:
    left_actions = normalized_action_sequence(left, structural=True)
    right_actions = normalized_action_sequence(right, structural=True)
    edit = normalized_edit_distance(left_actions, right_actions)
    jaccard_distance = 1.0 - ngram_jaccard(left_actions, right_actions)
    return (edit + jaccard_distance) / 2.0


def _transition_distance(left: AcquisitionTrajectory, right: AcquisitionTrajectory) -> float:
    left_items = tuple(
        zip(
            normalized_observation_sequence(left),
            normalized_action_sequence(left, structural=True),
            strict=True,
        )
    )
    right_items = tuple(
        zip(
            normalized_observation_sequence(right),
            normalized_action_sequence(right, structural=True),
            strict=True,
        )
    )
    return normalized_edit_distance(left_items, right_items)


def select_diverse_successes(
    trajectories: Sequence[AcquisitionTrajectory],
    *,
    max_per_case: int,
    min_distance: float,
) -> tuple[AcquisitionTrajectory, ...]:
    """Keep broad case coverage, then nonredundant variants by farthest-first."""

    if max_per_case < 1 or not 0.0 <= min_distance <= 1.0:
        raise ValueError("invalid diversity selection settings")
    grouped: dict[str, list[AcquisitionTrajectory]] = defaultdict(list)
    for record in trajectories:
        if record.outcome != "pass":
            raise ValueError("diversity selection only accepts successful trajectories")
        grouped[record.case_id].append(record)

    selected: list[AcquisitionTrajectory] = []
    for case_id in sorted(grouped):
        candidates = sorted(
            grouped[case_id],
            key=lambda record: (
                record.source_run_id,
                record.source_epoch_index,
                record.source_episode_id,
            ),
        )
        case_selected = [candidates.pop(0)]
        while candidates and len(case_selected) < max_per_case:
            ranked = sorted(
                (
                    (
                        min(_trajectory_distance(candidate, item) for item in case_selected),
                        candidate,
                    )
                    for candidate in candidates
                ),
                key=lambda item: (
                    -item[0],
                    item[1].source_run_id,
                    item[1].source_epoch_index,
                    item[1].source_episode_id,
                ),
            )
            distance, candidate = ranked[0]
            if distance < min_distance:
                break
            case_selected.append(candidate)
            candidates.remove(candidate)
        selected.extend(case_selected)
    return tuple(selected)


def select_one_success_per_case(
    trajectories: Sequence[AcquisitionTrajectory], *, seed: int
) -> tuple[AcquisitionTrajectory, ...]:
    """Sample one success per covered task without favoring short or early paths."""

    grouped: dict[str, list[AcquisitionTrajectory]] = defaultdict(list)
    for record in trajectories:
        if record.outcome != "pass":
            raise ValueError("success selection received a failed trajectory")
        grouped[record.case_id].append(record)
    generator = random.Random(seed)
    return tuple(
        generator.choice(
            sorted(
                grouped[case_id],
                key=lambda record: (
                    record.source_run_id,
                    record.source_epoch_index,
                    record.source_episode_id,
                ),
            )
        )
        for case_id in sorted(grouped)
    )


def diversity_summary(
    trajectories: Sequence[AcquisitionTrajectory],
) -> dict[str, object]:
    """Summarize within-case variation without using Thought text."""

    grouped: dict[str, list[AcquisitionTrajectory]] = defaultdict(list)
    for record in trajectories:
        grouped[record.case_id].append(record)
    per_case: list[dict[str, Any]] = []
    pair_distances: list[float] = []
    for case_id in sorted(grouped):
        records = grouped[case_id]
        exact = [normalized_action_sequence(record) for record in records]
        structural = [normalized_action_sequence(record, structural=True) for record in records]
        distances = [
            _trajectory_distance(records[left], records[right])
            for left in range(len(records))
            for right in range(left + 1, len(records))
        ]
        transition_distances = [
            _transition_distance(records[left], records[right])
            for left in range(len(records))
            for right in range(left + 1, len(records))
        ]
        pair_distances.extend(distances)
        per_case.append(
            {
                "case_id": case_id,
                "successful_trajectories": len(records),
                "unique_action_sequences": len(set(exact)),
                "unique_structural_action_sequences": len(set(structural)),
                "decision_lengths": sorted(len(actions) for actions in exact),
                "pair_distance_mean": sum(distances) / len(distances) if distances else None,
                "pair_distance_min": min(distances) if distances else None,
                "pair_distance_max": max(distances) if distances else None,
                "pair_transition_distance_mean": (
                    sum(transition_distances) / len(transition_distances)
                    if transition_distances
                    else None
                ),
            }
        )
    duplicate_trajectories = sum(
        item["successful_trajectories"] - item["unique_structural_action_sequences"]
        for item in per_case
    )
    return {
        "successful_trajectories": len(trajectories),
        "successful_cases": len(grouped),
        "cases_with_multiple_successes": sum(
            int(item["successful_trajectories"] > 1) for item in per_case
        ),
        "structural_duplicate_trajectories": duplicate_trajectories,
        "structural_duplicate_rate": (
            duplicate_trajectories / len(trajectories) if trajectories else 0.0
        ),
        "pair_distance_mean": (
            sum(pair_distances) / len(pair_distances) if pair_distances else None
        ),
        "per_case": per_case,
    }
