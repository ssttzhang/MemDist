"""Environment-independent MemDist algorithm core.

Nothing in this package may import a benchmark, MemRL, or a plan schema older
than the current one.  Those two rules are what let a new benchmark be added by
implementing :mod:`memdist.contracts` rather than by editing the algorithm.
"""

from __future__ import annotations

#: Maximum number of outer iterations one formal campaign may run.
MAX_OUTERS: int = 10

#: Discovery epochs available to the teacher inside one outer iteration.
MAX_DISCOVERY_EPOCHS: int = 8

#: Discovery epoch at which the teacher is first audited.  Earlier epochs are
#: never certified, so a teacher look before this epoch cannot promote.
FIRST_TEACHER_AUDIT_EPOCH: int = 5

#: Student checkpoint epochs that carry an acceptance check.  The first block
#: trains five epochs, then every second epoch is checked, and the fourth check
#: is terminal.
STUDENT_CHECK_EPOCHS: tuple[int, ...] = (5, 7, 9, 11)

__all__ = [
    "FIRST_TEACHER_AUDIT_EPOCH",
    "MAX_DISCOVERY_EPOCHS",
    "MAX_OUTERS",
    "STUDENT_CHECK_EPOCHS",
]
