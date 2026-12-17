"""Quality metrics: distribution of final fitness, error to the known optimum, feasibility."""

import math
from collections.abc import Sequence

import numpy as np

from cmenlab.measures.base import MetricContext, ScalarMetric, TrialRecord, fitness_array, target_errors


def _std(trials: Sequence[TrialRecord], _ctx: MetricContext) -> float:
    fits = fitness_array(trials)
    return float(np.std(fits, ddof=1)) if len(fits) > 1 else 0.0


def _iqr(trials: Sequence[TrialRecord], _ctx: MetricContext) -> float:
    fits = fitness_array(trials)
    return float(np.subtract(*np.percentile(fits, [75, 25]))) if len(fits) > 0 else 0.0


def _err_std(trials: Sequence[TrialRecord], ctx: MetricContext) -> float | None:
    errs = target_errors(trials, ctx)
    if errs is None:
        return None
    return float(np.std(errs, ddof=1)) if len(errs) > 1 else 0.0


def _valid_cv(trials: Sequence[TrialRecord]) -> np.ndarray:
    cv = np.asarray([np.nan if t.cv is None else t.cv for t in trials], dtype=float)
    return cv[~np.isnan(cv)]


def _feas_rate_pct(trials: Sequence[TrialRecord], ctx: MetricContext) -> float | None:
    valid = _valid_cv(trials)
    return float(np.mean(valid <= ctx.feas_tol) * 100.0) if valid.size > 0 else None


def _mean_cv(trials: Sequence[TrialRecord], _ctx: MetricContext) -> float | None:
    valid = _valid_cv(trials)
    return float(np.mean(valid)) if valid.size > 0 else None


def _x_err_mean(trials: Sequence[TrialRecord], ctx: MetricContext) -> float | None:
    if ctx.x_global is None:
        return None
    xg = np.asarray(ctx.x_global, dtype=float).ravel()
    if xg.size == 0 or np.any(np.isnan(xg)):
        return None
    scale = math.sqrt(max(ctx.ndim, 1))
    x_errs = [
        float(np.linalg.norm(np.asarray(t.solution, dtype=float).ravel() - xg) / scale)
        for t in trials
        if t.solution is not None and np.asarray(t.solution).size == xg.size
    ]
    return float(np.mean(x_errs)) if x_errs else None


BEST = ScalarMetric("best", lambda t, c: float((np.max if c.maximize else np.min)(fitness_array(t))))
WORST = ScalarMetric("worst", lambda t, c: float((np.min if c.maximize else np.max)(fitness_array(t))))
MEAN = ScalarMetric("mean", lambda t, _c: float(np.mean(fitness_array(t))))
MEDIAN = ScalarMetric("median", lambda t, _c: float(np.median(fitness_array(t))))
STD = ScalarMetric("std", _std)
IQR = ScalarMetric("IQR", _iqr)
ERR_BEST = ScalarMetric(
    "err_best", lambda t, c: None if (e := target_errors(t, c)) is None else float(np.min(e))
)
ERR_MEAN = ScalarMetric(
    "err_mean", lambda t, c: None if (e := target_errors(t, c)) is None else float(np.mean(e))
)
ERR_MEDIAN = ScalarMetric(
    "err_median", lambda t, c: None if (e := target_errors(t, c)) is None else float(np.median(e))
)
ERR_STD = ScalarMetric("err_std", _err_std)
X_ERR_MEAN = ScalarMetric("x_err_mean", _x_err_mean)
FEAS_RATE_PCT = ScalarMetric("feas_rate_pct", _feas_rate_pct)
MEAN_CV = ScalarMetric("mean_cv", _mean_cv)
