"""ALFWorld sampling helper; the shared acquisition algorithm lives in core."""

import hashlib
import math
from collections import defaultdict
from collections.abc import Sequence

from memdist.core.acquisition import (  # noqa: F401
    PassKAcquisition,
    PassKCheckpoint,
    PassKPhase,
    acquire_successful_passk,
    diversity_summary,
    ngram_jaccard,
    normalized_action_sequence,
    normalized_edit_distance,
    normalized_observation_sequence,
    select_diverse_successes,
    select_one_success_per_case,
)


def stratified_training_sample(
    training_pool: Sequence[str], *, limit: int, seed: int
) -> tuple[str, ...]:
    """Choose a deterministic family-proportional canary from the train pool."""

    from memdist.benchmarks.alfworld.families import task_family

    if limit < 1 or limit > len(training_pool):
        raise ValueError("pilot limit must be within the training-pool size")
    by_family: dict[str, list[str]] = defaultdict(list)
    for case_id in training_pool:
        by_family[task_family(case_id)].append(case_id)
    raw = {
        family: limit * len(cases) / len(training_pool) for family, cases in by_family.items()
    }
    quotas = {family: math.floor(value) for family, value in raw.items()}
    for family in sorted(raw, key=lambda name: (-(raw[name] - quotas[name]), name))[
        : limit - sum(quotas.values())
    ]:
        quotas[family] += 1
    chosen: list[str] = []
    for family in sorted(by_family):
        ordered = sorted(
            by_family[family],
            key=lambda case_id: (
                hashlib.sha256(f"{seed}:passk:{family}:{case_id}".encode()).hexdigest(),
                case_id,
            ),
        )
        chosen.extend(ordered[: quotas[family]])
    return tuple(
        sorted(
            chosen,
            key=lambda case_id: (
                hashlib.sha256(f"{seed}:passk-order:{case_id}".encode()).hexdigest(),
                case_id,
            ),
        )
    )
