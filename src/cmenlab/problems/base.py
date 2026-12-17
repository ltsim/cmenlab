"""The benchmark problem: a box-bounded objective plus the metadata the metrics need."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import cmenpy as cm
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

BenchmarkKind = Literal["continuous", "constrained", "combinatorial", "discrete", "mixed"]
BENCHMARK_KINDS: tuple[BenchmarkKind, ...] = (
    "continuous",
    "constrained",
    "combinatorial",
    "discrete",
    "mixed",
)


class DimensionError(ValueError):
    """Raised when a problem or suite is incompatible with a requested dimension."""


@dataclass(frozen=True, eq=False)
class Problem:
    """A single-objective benchmark problem (box-bounded or backed by a ``cmenpy`` decoder space).

    ``fn`` receives one solution ``(ndim,)`` and returns a float (or a 1-element array). With
    ``vectorized=True`` it receives a whole block ``(n, ndim)`` and returns ``(n,)``, e.g. a numba
    ``guvectorize`` kernel. ``violation`` maps a solution to its total constraint violation. Without
    ``f_global`` the error and success metrics are NaN. ``space`` holds an optional ``cmenpy``
    ``BaseDecoder`` (e.g. ``cm.tours(dist)``, ``cm.permutations(n)``, ``cm.knapsack(...)``,
    ``cm.Space(...)``); when provided, ``low`` and ``up`` default to ``space.bounds``.

    Raises:
        ValueError: Invalid bounds or ``sense``.
    """

    name: str
    fn: Callable[[np.ndarray], Any]
    low: Any = None  # any 1-D sequence; stored as a float array
    up: Any = None
    sense: str = "min"
    vectorized: bool = False
    category: str = "Custom"
    f_global: float | None = None
    x_global: np.ndarray | None = None
    violation: Callable[[np.ndarray], float] | None = None
    space: Any = None

    def __post_init__(self) -> None:
        raw_low, raw_up = self.low, self.up
        if self.space is not None and (raw_low is None or raw_up is None):
            bounds = self.space.bounds
            raw_low = bounds.lows if raw_low is None else raw_low
            raw_up = bounds.ups if raw_up is None else raw_up
        if raw_low is None or raw_up is None:
            raise ValueError(f"{self.name}: low and up are required unless space is provided")
        low = np.array(raw_low, dtype=float)
        up = np.array(raw_up, dtype=float)
        if low.ndim != 1 or low.shape != up.shape or low.size == 0 or np.any(low > up):
            raise ValueError(f"{self.name}: low and up must be equal-length 1-D sequences with low <= up")
        if self.sense not in {"min", "max"}:
            raise ValueError(f"{self.name}: sense must be 'min' or 'max', got {self.sense!r}")
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "up", up)

    @property
    def n_dims(self) -> int:
        return len(self.low)

    def evaluate(self, block: np.ndarray) -> np.ndarray:
        """Objective values ``(n,)`` of a block ``(n, ndim)``."""
        if self.vectorized:
            return np.asarray(self.fn(block), dtype=float).reshape(len(block))
        return np.array([np.asarray(self.fn(row)).ravel()[0] for row in block], dtype=float)


def infer_problem_kind(prob: Problem) -> BenchmarkKind:
    """Classify a ``Problem`` into its canonical ``BenchmarkKind``."""
    if prob.space is not None:
        if isinstance(prob.space, (cm.Tours, cm.Permutations)):
            return "combinatorial"
        if isinstance(prob.space, cm.Space):
            return "mixed"
        return "discrete"
    if prob.category == "TSP":
        return "combinatorial"
    if prob.violation is not None or prob.category.startswith("Enoppy"):
        return "constrained"
    return "continuous"
