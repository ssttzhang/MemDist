"""ScienceWorld-only units for the existing paired-AWT quality floor."""

from __future__ import annotations

import math

from memdist.benchmarks.scienceworld.adapter import ScienceWorldAdapter
from memdist.core.paired_advantage import acquire_paired_advantage
from memdist.core.workflow import Acquisition


def native_floor_to_reward(native_score: float | None) -> float | None:
    """AWT uses native/100, not the separate affine score used by eval gates."""
    if native_score is None:
        return None
    if (
        isinstance(native_score, bool)
        or not isinstance(native_score, (float, int))
        or not math.isfinite(native_score)
        or not 0 <= native_score <= 100
    ):
        raise ValueError("ScienceWorld teacher native-score floor must be finite and in [0, 100]")
    return native_score / 100.0


def acquire_scienceworld_paired_advantage(
    adapter: ScienceWorldAdapter,
    *,
    model_id: str,
    data_index: int,
    minimum_teacher_native_score: float | None = None,
) -> Acquisition:
    """Keep the stock retries and strict advantage; optionally require completion quality."""
    return acquire_paired_advantage(
        adapter,
        model_id=model_id,
        data_index=data_index,
        teacher_max_attempts=10,
        student_reward_ceiling=1.0,
        minimum_teacher_reward=native_floor_to_reward(minimum_teacher_native_score),
    )
