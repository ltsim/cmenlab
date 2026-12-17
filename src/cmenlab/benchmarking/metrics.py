"""Per-cell statistics and cross-algorithm inference (re-exported from cmenlab.measures)."""

import math
from collections.abc import Sequence
from typing import TypeVar

import numpy as np

from cmenlab.measures.base import (
    MetricContext,
    ProblemAlgorithmStats,
    TrialRecord,
)
from cmenlab.measures.dynamics import average_trajectory
from cmenlab.measures.inference import (
    FriedmanTestResult,
    WilcoxonComparison,
    apply_holm_bonferroni,
    compute_friedman_posthoc,
    compute_friedman_ranks,
    compute_friedman_ranks_by_category,
    compute_friedman_ranks_by_ndim,
    compute_friedman_test,
    compute_friedman_test_by_ndim,
    compute_wilcoxon_test,
)
from cmenlab.measures.registry import MetricSet

__all__ = [
    "FriedmanTestResult",
    "ProblemAlgorithmStats",
    "WilcoxonComparison",
    "apply_holm_bonferroni",
    "compute_friedman_posthoc",
    "compute_friedman_ranks",
    "compute_friedman_ranks_by_category",
    "compute_friedman_ranks_by_ndim",
    "compute_friedman_test",
    "compute_friedman_test_by_ndim",
    "compute_problem_stats",
    "compute_wilcoxon_test",
]

_DEFAULT_SET = MetricSet()
_T = TypeVar("_T")


def _trial_records(  # noqa: PLR0913, PLR0917  # mirrors the public compute_problem_stats parameters
    fitness: list[float],
    time_s: list[float],
    convergence: list[list[float]] | None,
    diversity: list[list[float]] | None,
    exploration: list[list[float]] | None,
    exploitation: list[list[float]] | None,
    stagnation: list[int] | None,
    nfe: list[int] | None,
    nfe_trajectories: list[list[float]] | None,
    std_fit: list[list[float]] | None,
    solutions: list[np.ndarray] | None,
    cv: list[float] | None,
    stop_reasons: list[str] | None,
    epoch_series: list[dict[str, list[float]]] | None,
    init: list[tuple[float, float]] | None = None,
) -> list[TrialRecord]:
    def at(seq: Sequence[_T] | None, i: int) -> _T | None:
        return seq[i] if seq is not None and i < len(seq) else None

    records: list[TrialRecord] = []
    for i, fit in enumerate(fitness):
        nfe_i = at(nfe, i)
        cv_i = at(cv, i)
        records.append(
            TrialRecord(
                fitness=float(fit),
                time_s=float(time_s[i]) if i < len(time_s) else 0.0,
                nfe=int(nfe_i) if nfe_i is not None else 0,
                convergence=list(at(convergence, i) or []),
                nfe_trajectory=list(at(nfe_trajectories, i) or []),
                diversity=list(at(diversity, i) or []),
                exploration=list(at(exploration, i) or []),
                exploitation=list(at(exploitation, i) or []),
                stagnation=at(stagnation, i),
                std_fit=list(at(std_fit, i) or []),
                solution=at(solutions, i),
                cv=None if cv_i is None else float(cv_i),
                stop_reason=at(stop_reasons, i) or None,
                epoch_series=dict(at(epoch_series, i) or {}),
                init=at(init, i),
            )
        )
    return records


def _stagnation(values: dict[str, float]) -> float:
    """Computed stagnation is stored int-valued (as before); absent stays NaN."""
    value = _value(values, "stagnation_epochs")
    return value if math.isnan(value) else int(value)


def _value(values: dict[str, float], key: str) -> float:
    """Value of a metric computed for this cell; NaN when excluded, disabled or not applicable."""
    return values.get(key, math.nan)


def compute_problem_stats(  # noqa: PLR0913, PLR0917  # public stats API; positional order is used by callers
    problem_name: str,
    problem_category: str,
    ndim: int,
    algorithm_name: str,
    trials_fitness: list[float],
    trials_time_s: list[float],
    trials_convergence: list[list[float]] | None = None,
    trials_diversity: list[list[float]] | None = None,
    trials_exploration: list[list[float]] | None = None,
    trials_exploitation: list[list[float]] | None = None,
    trials_stagnation: list[int] | None = None,
    trials_nfe: list[int] | None = None,
    f_global: float | None = None,
    x_global: np.ndarray | None = None,
    trials_nfe_trajectories: list[list[float]] | None = None,
    trials_std_fit: list[list[float]] | None = None,
    trials_solutions: list[np.ndarray] | None = None,
    trials_cv: list[float] | None = None,
    tol: float = 1e-8,
    *,
    metric_set: MetricSet | None = None,
    trials_stop_reason: list[str] | None = None,
    trials_epoch_series: list[dict[str, list[float]]] | None = None,
    trials_init_best: list[float] | None = None,
    trials_init_nfe: list[float] | None = None,
    maximize: bool = False,
) -> ProblemAlgorithmStats:
    """Compute statistical, convergence, and population dynamic metrics across independent trials.

    `metric_set` (keyword-only) replaces the default metrics for this cell; its values land in `values`.
    `trials_stop_reason` (keyword-only) is the per-trial stop criterion; counts land in `stop_reasons`.
    `trials_init_best` (keyword-only) is the best of each initial population, kept as given; with
    `trials_init_nfe` (its evaluations) a target already hit at initialization counts for `nfe_to_target`.
    Metrics that are excluded or not applicable are NaN in the stats fields, never zero.
    """
    trials = _trial_records(
        trials_fitness,
        trials_time_s,
        trials_convergence,
        trials_diversity,
        trials_exploration,
        trials_exploitation,
        trials_stagnation,
        trials_nfe,
        trials_nfe_trajectories,
        trials_std_fit,
        trials_solutions,
        trials_cv,
        trials_stop_reason,
        trials_epoch_series,
        list(zip(trials_init_best, trials_init_nfe, strict=True))
        if trials_init_best is not None and trials_init_nfe is not None
        else None,
    )
    ctx = MetricContext(
        f_global=f_global,
        x_global=x_global,
        tol=tol,
        ndim=ndim,
        problem_name=problem_name,
        problem_category=problem_category,
        maximize=maximize,
    )
    values = (metric_set or _DEFAULT_SET).compute_cell(trials, ctx)

    fits = np.asarray(trials_fitness, dtype=float)
    times = np.asarray(trials_time_s, dtype=float)
    nfes = [int(v) for v in trials_nfe] if trials_nfe is not None else []
    stop_reasons: dict[str, int] = {}
    for reason in trials_stop_reason or []:
        if reason:
            stop_reasons[reason] = stop_reasons.get(reason, 0) + 1
    return ProblemAlgorithmStats(
        problem_name=problem_name,
        problem_category=problem_category,
        ndim=ndim,
        algorithm_name=algorithm_name,
        n_trials=len(fits),
        best=_value(values, "best"),
        worst=_value(values, "worst"),
        mean=_value(values, "mean"),
        median=_value(values, "median"),
        std=_value(values, "std"),
        mean_time_s=_value(values, "mean_time_s"),
        mean_nfe=_value(values, "mean_nfe"),
        f_global=float(f_global) if f_global is not None else math.nan,
        mean_diversity=_value(values, "mean_diversity"),
        final_diversity=_value(values, "final_diversity"),
        mean_exploration_pct=_value(values, "mean_exploration_pct"),
        mean_exploitation_pct=_value(values, "mean_exploitation_pct"),
        stagnation_epochs=_stagnation(values),
        iqr=_value(values, "IQR"),
        err_best=_value(values, "err_best"),
        err_mean=_value(values, "err_mean"),
        err_median=_value(values, "err_median"),
        err_std=_value(values, "err_std"),
        success_rate_pct=_value(values, "success_rate_pct"),
        auc_norm=_value(values, "auc_norm"),
        ecdf_auc=_value(values, "ecdf_auc"),
        nfe_to_target=_value(values, "nfe_to_target"),
        ert=_value(values, "ert"),
        pop_std_final=_value(values, "pop_std_final"),
        x_err_mean=_value(values, "x_err_mean"),
        feas_rate_pct=_value(values, "feas_rate_pct"),
        mean_cv=_value(values, "mean_cv"),
        trials_fitness=fits.tolist(),
        trials_time_s=times.tolist(),
        trials_nfe=nfes,
        trials_cv=[math.nan if t.cv is None else t.cv for t in trials],
        trials_init_best=[float(v) for v in trials_init_best or []],
        trials_convergence=[list(t.convergence) for t in trials] if trials_convergence is not None else [],
        trials_nfe_trajectory=[list(t.nfe_trajectory) for t in trials]
        if trials_nfe_trajectories is not None
        else [],
        trials_epoch_series=[dict(t.epoch_series) for t in trials] if trials_epoch_series is not None else [],
        mean_convergence=average_trajectory([t.convergence for t in trials]),
        mean_nfe_trajectory=average_trajectory([t.nfe_trajectory for t in trials]),
        diversity_trajectory=average_trajectory([t.diversity for t in trials]),
        exploration_trajectory=average_trajectory([t.exploration for t in trials]),
        exploitation_trajectory=average_trajectory([t.exploitation for t in trials]),
        stop_reasons=stop_reasons,
        values=values,
        maximize=maximize,
    )
