"""Cost and success metrics: evaluations and time spent, hit rate, NFE to target, ERT, AUC."""

from collections.abc import Sequence

import numpy as np

from cmenlab.measures.base import MetricContext, ScalarMetric, TrialRecord, target_errors


def _hits(trials: Sequence[TrialRecord], ctx: MetricContext) -> tuple[list[float], float] | None:
    """NFE at the first hit for successful trials, and total NFE summed over all trials (ERT numerator)."""
    errs = target_errors(trials, ctx)
    if errs is None or ctx.f_global is None:
        return None
    fg = float(ctx.f_global)
    succ: list[float] = []
    total = 0.0
    for trial, err in zip(trials, errs, strict=True):
        trial_total = _trial_total_nfe(trial)
        hit: float | None = None
        if trial.init is not None and abs(trial.init[0] - fg) <= ctx.tol:
            hit = trial.init[1]
        elif trial.convergence:
            hit_idx = next((i for i, v in enumerate(trial.convergence) if abs(v - fg) <= ctx.tol), None)
            if hit_idx is not None:
                hit = (
                    float(trial.nfe_trajectory[min(hit_idx, len(trial.nfe_trajectory) - 1)])
                    if trial.nfe_trajectory
                    else trial_total
                )
        elif err <= ctx.tol:
            hit = trial_total
        if hit is not None:
            succ.append(hit)
            total += hit
        else:
            total += trial_total
    return succ, total


def _success_rate_pct(trials: Sequence[TrialRecord], ctx: MetricContext) -> float | None:
    errs = target_errors(trials, ctx)
    return None if errs is None else float(np.mean(errs <= ctx.tol) * 100.0)


def _nfe_to_target(trials: Sequence[TrialRecord], ctx: MetricContext) -> float | None:
    hits = _hits(trials, ctx)
    return float(np.mean(hits[0])) if hits and hits[0] else None


def _ert(trials: Sequence[TrialRecord], ctx: MetricContext) -> float | None:
    hits = _hits(trials, ctx)
    if hits is None:
        return None
    succ, total = hits
    return total / len(succ) if succ else float("inf")


def _auc_norm(trials: Sequence[TrialRecord], ctx: MetricContext) -> float | None:
    """Area under ``(f(t) - f_ref) / (f(0) - f_ref)``, with ``f_ref`` the known optimum, else the run's best.

    A run that never leaves its starting value scores 1 (no progress), unless it started at the optimum.
    """
    orient = -1.0 if ctx.maximize else 1.0
    f_ref = None if ctx.f_global is None or not np.isfinite(ctx.f_global) else orient * float(ctx.f_global)
    aucs: list[float] = []
    for trial in trials:
        c = orient * np.asarray(trial.convergence, dtype=float)
        if c.size == 0 or not np.all(np.isfinite(c)):
            continue
        ref = float(np.min(c)) if f_ref is None else f_ref
        span = float(c[0]) - ref
        if span <= 1e-12:
            aucs.append(0.0 if f_ref is not None else 1.0)
        elif c.size == 1:
            aucs.append(1.0)
        else:
            c_norm = np.clip((c - ref) / span, 0.0, 1.0)
            aucs.append(float(np.trapezoid(c_norm, np.linspace(0.0, 1.0, c.size))))
    return float(np.mean(aucs)) if aucs else None


DEFAULT_ECDF_TARGETS: np.ndarray = np.logspace(2, -8, 51)


def _trial_total_nfe(trial: TrialRecord) -> float:
    if trial.nfe > 0:
        return float(trial.nfe)
    if trial.nfe_trajectory:
        last = float(trial.nfe_trajectory[-1])
        return last if np.isfinite(last) else 0.0
    return 0.0


def _default_nfe_grid(trials: Sequence[TrialRecord]) -> np.ndarray:
    """Sorted unique positive NFEs from trials (falling back to non-negative if none are positive)."""
    nfes: list[float] = []
    for trial in trials:
        if trial.init is not None and np.isfinite(trial.init[1]):
            nfes.append(float(trial.init[1]))
        if trial.nfe_trajectory:
            nfes.extend(float(v) for v in trial.nfe_trajectory if np.isfinite(v))
        if trial.nfe > 0:
            nfes.append(float(trial.nfe))
    if not nfes:
        nfes.extend(_trial_total_nfe(trial) for trial in trials)
    raw = np.asarray(nfes, dtype=float)
    arr = np.unique(raw[np.isfinite(raw)])
    pos = arr[arr > 0.0]
    return pos if pos.size > 0 else arr


def _trial_hit_nfes(
    trial: TrialRecord,
    fg: float,
    orient: float,
    targets: np.ndarray,
) -> np.ndarray:
    """First NFE at which ``trial`` reaches each target precision (``inf`` if never reached)."""
    trial_total = _trial_total_nfe(trial)
    vals: list[float] = []
    nfes: list[float] = []
    if trial.init is not None and np.isfinite(trial.init[0]):
        vals.append(float(trial.init[0]))
        nfes.append(float(trial.init[1]) if np.isfinite(trial.init[1]) else 0.0)
    if trial.convergence:
        traj = trial.nfe_trajectory
        for i, v in enumerate(trial.convergence):
            vals.append(float(v))
            nfe_i = float(traj[min(i, len(traj) - 1)]) if traj else trial_total
            nfes.append(nfe_i if np.isfinite(nfe_i) else trial_total)
    else:
        vals.append(float(trial.fitness))
        nfes.append(trial_total)

    val_arr = np.asarray(vals, dtype=float)
    nfe_arr = np.asarray(nfes, dtype=float)
    errs = np.where(np.isfinite(val_arr), np.maximum(0.0, orient * (val_arr - fg)), np.inf)
    hits = errs[:, None] <= targets[None, :]
    any_hit = hits.any(axis=0)
    first_idx = np.argmax(hits, axis=0)
    return np.where(any_hit, nfe_arr[first_idx], np.inf)


def _resolve_nfe_grid(
    trials: Sequence[TrialRecord], nfe_grid: Sequence[float] | np.ndarray | None
) -> np.ndarray:
    if nfe_grid is None:
        return _default_nfe_grid(trials)
    raw = np.asarray(nfe_grid, dtype=float)
    return np.unique(raw[np.isfinite(raw)])


def ecdf_curve(
    trials: Sequence[TrialRecord],
    ctx: MetricContext,
    targets: Sequence[float] | np.ndarray | None = None,
    nfe_grid: Sequence[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Empirical CDF of ``(trial, target)`` hits over NFE, or None without a finite ``f_global``."""
    if ctx.f_global is None or not np.isfinite(ctx.f_global) or not trials:
        return None
    t_arr = DEFAULT_ECDF_TARGETS if targets is None else np.asarray(targets, dtype=float)
    if t_arr.size == 0:
        return None
    grid = _resolve_nfe_grid(trials, nfe_grid)
    if grid.size == 0:
        return None

    fg = float(ctx.f_global)
    orient = -1.0 if ctx.maximize else 1.0
    hit_nfes = np.concatenate([_trial_hit_nfes(tr, fg, orient, t_arr) for tr in trials])
    hit_nfes.sort()
    ecdf = np.searchsorted(hit_nfes, grid, side="right") / float(hit_nfes.size)
    return grid, ecdf


def _ecdf_auc(trials: Sequence[TrialRecord], ctx: MetricContext) -> float | None:
    """Normalized area under the ECDF curve over log10(NFE) (linear if span <= 1e-12), in [0, 1]."""
    curve = ecdf_curve(trials, ctx)
    if curve is None:
        return None
    grid, ecdf = curve
    x = np.log10(grid) if np.all(grid > 0.0) else grid
    span = float(x[-1] - x[0])
    if span <= 1e-12:
        lin_span = float(grid[-1] - grid[0])
        if lin_span <= 1e-12:
            return float(ecdf[-1])
        x = grid
        span = lin_span
    return float(np.clip(np.trapezoid(ecdf, x) / span, 0.0, 1.0))


MEAN_NFE = ScalarMetric("mean_nfe", lambda t, _c: float(np.mean([tr.nfe for tr in t])) if t else 0.0)
MEAN_TIME_S = ScalarMetric("mean_time_s", lambda t, _c: float(np.mean([tr.time_s for tr in t])) if t else 0.0)
SUCCESS_RATE_PCT = ScalarMetric("success_rate_pct", _success_rate_pct)
NFE_TO_TARGET = ScalarMetric("nfe_to_target", _nfe_to_target)
ERT = ScalarMetric("ert", _ert)
AUC_NORM = ScalarMetric("auc_norm", _auc_norm)
ECDF_AUC = ScalarMetric("ecdf_auc", _ecdf_auc)
