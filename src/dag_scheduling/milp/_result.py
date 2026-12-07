"""Backend values before independent schedule validation."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SolverValues:
    status: str
    termination: str
    runtime: float
    best_bound: float | None
    objective: float | None
    starts: dict[int, float | None]
    assignments: dict[tuple[int, int], float | None]
