"""Contracts between the environment-independent core and one benchmark.

Importing from this package must never pull in benchmark code, so that the
core can be type-checked and tested without any environment installed.
"""

from __future__ import annotations

from memdist.contracts.acceptance import (
    AcceptanceGate,
    CaseOutcomes,
    GateDecision,
    PairedTally,
    tally,
)
from memdist.contracts.benchmark import (
    BenchmarkAdapter,
    MemoryAccess,
    MemoryCarry,
    RolloutBatch,
    RolloutPurpose,
)
from memdist.contracts.sft import ModelTrainer, SFTExample, SFTMessage, TrainingCheckpoint

__all__ = [
    "AcceptanceGate",
    "BenchmarkAdapter",
    "CaseOutcomes",
    "GateDecision",
    "MemoryAccess",
    "MemoryCarry",
    "ModelTrainer",
    "PairedTally",
    "RolloutBatch",
    "RolloutPurpose",
    "SFTExample",
    "SFTMessage",
    "TrainingCheckpoint",
    "tally",
]
