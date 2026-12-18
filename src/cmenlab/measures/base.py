"""Core types of the metrics API: raw trial records, evaluation context and the Metric protocol."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class ProblemAlgorithmStats:
    """Statistical summary for an algorithm on a specific problem over N trials.

    Every metric-derived field defaults to NaN: a metric that was excluded, disabled or not applicable
    leaves NaN (exporters write it blank), never a fabricated zero.
    """

    problem_name: str
    problem_category: str
    ndim: int
    algorithm_name: str
    n_trials: int
    best: float
    worst: float
    mean: float
    median: float
    std: float
    mean_time_s: float
    mean_nfe: float = math.nan
    f_global: float = math.nan
    # Population dynamic metrics
    mean_diversity: float = math.nan
    final_diversity: float = math.nan
    mean_exploration_pct: float = math.nan
    mean_exploitation_pct: float = math.nan
    stagnation_epochs: float = math.nan  # int-valued when computed
    # Tier A evaluation metrics
    iqr: float = math.nan
    err_best: float = math.nan
    err_mean: float = math.nan
    err_median: float = math.nan
    err_std: float = math.nan
    success_rate_pct: float = math.nan
    auc_norm: float = math.nan
    ecdf_auc: float = math.nan
    nfe_to_target: float = math.nan
    ert: float = math.nan
    pop_std_final: float = math.nan
    # Tier B evaluation metrics
    x_err_mean: float = math.nan
    feas_rate_pct: float = math.nan
    mean_cv: float = math.nan
    # Stop reasons of the trials (reason -> number of trials); empty when none were recorded
    stop_reasons: dict[str, int] = field(default_factory=dict)
    # Trajectories
    trials_fitness: list[float] = field(default_factory=list)
    trials_time_s: list[float] = field(default_factory=list)
    trials_nfe: list[int] = field(default_factory=list)
    trials_cv: list[float] = field(default_factory=list)  # constraint violation per trial, NaN without one
    trials_init_best: list[float] = field(default_factory=list)  # best of each initial population
    trials_convergence: list[list[float]] = field(default_factory=list)  # best-so-far per epoch, per trial
    trials_nfe_trajectory: list[list[float]] = field(default_factory=list)  # NFE per epoch, per trial
    trials_epoch_series: list[dict[str, list[float]]] = field(default_factory=list)  # per trial
    mean_convergence: list[float] = field(default_factory=list)
    mean_nfe_trajectory: list[float] = field(default_factory=list)
    diversity_trajectory: list[float] = field(default_factory=list)
    exploration_trajectory: list[float] = field(default_factory=list)
    exploitation_trajectory: list[float] = field(default_factory=list)
    # Every metric value computed for this cell (defaults + custom); exporters may add columns from it
    values: dict[str, float] = field(default_factory=dict)
    maximize: bool = False  # True when higher fitness is better


@dataclass
class TrialRecord:
    """Raw outcome of one independent trial; optional fields are empty/None when not recorded."""

    fitness: float
    time_s: float = 0.0
    nfe: int = 0  # 0 means "not recorded"; metrics then fall back to the trajectory
    convergence: list[float] = field(default_factory=list)
    nfe_trajectory: list[float] = field(default_factory=list)
    diversity: list[float] = field(default_factory=list)
    exploration: list[float] = field(default_factory=list)
    exploitation: list[float] = field(default_factory=list)
    stagnation: int | None = None
    std_fit: list[float] = field(default_factory=list)
    solution: np.ndarray | None = None
    cv: float | None = None
    stop_reason: str | None = None
    epoch_series: dict[str, list[float]] = field(default_factory=dict)  # custom per-epoch metrics
    init: tuple[float, float] | None = None  # (best, NFE) of the initial population, when recorded


@dataclass(frozen=True)
class MetricContext:
    """Cell-level inputs shared by all metrics of one (problem, algorithm) pair."""

    f_global: float | None = None
    x_global: np.ndarray | None = None
    tol: float = 1e-8
    feas_tol: float = 1e-6
    ref_algo: str | None = None
    ndim: int = 1
    problem_name: str = ""
    problem_category: str = ""
    maximize: bool = False


class Metric(Protocol):
    """Unit of computation: returns named values for one cell (or one suite)."""

    @property
    def name(self) -> str: ...

    def compute(self, trials: Sequence[TrialRecord], ctx: MetricContext) -> dict[str, float]: ...


@dataclass(frozen=True)
class ScalarMetric:
    """Metric producing one value under `name`; `fn` returns None when not applicable (key omitted)."""

    name: str
    fn: Callable[[Sequence[TrialRecord], MetricContext], float | None]

    def compute(self, trials: Sequence[TrialRecord], ctx: MetricContext) -> dict[str, float]:
        value = self.fn(trials, ctx)
        return {} if value is None else {self.name: float(value)}


@dataclass(frozen=True)
class DictMetric:
    """Metric producing a dictionary of named values under `name`."""

    name: str
    fn: Callable[[Sequence[TrialRecord], MetricContext], dict[str, float]]

    def compute(self, trials: Sequence[TrialRecord], ctx: MetricContext) -> dict[str, float]:
        return self.fn(trials, ctx)


def fitness_array(trials: Sequence[TrialRecord]) -> np.ndarray:
    return np.asarray([t.fitness for t in trials], dtype=float)


def target_errors(trials: Sequence[TrialRecord], ctx: MetricContext) -> np.ndarray | None:
    """``|fitness - f_global|`` per trial, or None when no known optimum is available."""
    if ctx.f_global is None or math.isnan(float(ctx.f_global)) or not trials:
        return None
    return np.abs(fitness_array(trials) - float(ctx.f_global))
