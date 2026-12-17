"""Population-dynamics metrics: diversity, exploration/exploitation, stagnation, final spread."""

from collections.abc import Sequence

import numpy as np

from cmenlab.measures.base import Metric, MetricContext, ScalarMetric, TrialRecord


def average_trajectory(trajectories: Sequence[Sequence[float]]) -> list[float]:
    """Element-wise mean across trials; shorter trajectories are padded with their last value."""
    non_empty = [list(c) for c in trajectories if len(c) > 0]
    if not non_empty:
        return []
    max_len = max(len(c) for c in non_empty)
    padded = [c + [c[-1]] * (max_len - len(c)) for c in non_empty]
    return [float(x) for x in np.mean(np.asarray(padded, dtype=float), axis=0)]


def _mean_of(traj: list[float]) -> float:
    return float(np.mean(traj)) if traj else 0.0


def _final_of(traj: list[float]) -> float:
    return float(traj[-1]) if traj else 0.0


def _diversity(trials: Sequence[TrialRecord]) -> list[float]:
    return average_trajectory([t.diversity for t in trials])


def _exploration(trials: Sequence[TrialRecord]) -> list[float]:
    return average_trajectory([t.exploration for t in trials])


def _exploitation(trials: Sequence[TrialRecord]) -> list[float]:
    return average_trajectory([t.exploitation for t in trials])


def _stagnation(trials: Sequence[TrialRecord], _ctx: MetricContext) -> float:
    vals = [t.stagnation for t in trials if t.stagnation is not None]
    return float(round(float(np.mean(vals)))) if vals else 0.0


def _pop_std_final(trials: Sequence[TrialRecord], _ctx: MetricContext) -> float:
    finals = [float(t.std_fit[-1]) for t in trials if t.std_fit]
    return float(np.mean(finals)) if finals else 0.0


MEAN_DIVERSITY = ScalarMetric("mean_diversity", lambda t, _c: _mean_of(_diversity(t)))
FINAL_DIVERSITY = ScalarMetric("final_diversity", lambda t, _c: _final_of(_diversity(t)))
MEAN_EXPLORATION_PCT = ScalarMetric("mean_exploration_pct", lambda t, _c: _mean_of(_exploration(t)))
MEAN_EXPLOITATION_PCT = ScalarMetric("mean_exploitation_pct", lambda t, _c: _mean_of(_exploitation(t)))
STAGNATION_EPOCHS = ScalarMetric("stagnation_epochs", _stagnation)
POP_STD_FINAL = ScalarMetric("pop_std_final", _pop_std_final)


STOP_VALUE_PREFIX = (
    "stop_"  # value keys of the stop-reason counts; rendered as a Stop_Reasons column, not extras
)


def _stop_counts(trials: Sequence[TrialRecord], _ctx: MetricContext) -> dict[str, float]:
    counts: dict[str, float] = {}
    for trial in trials:
        if trial.stop_reason is not None and len(trial.stop_reason) > 0:
            key = f"{STOP_VALUE_PREFIX}{trial.stop_reason}"
            counts[key] = counts.get(key, 0.0) + 1.0
    return counts


class _StopReasonCounts:
    """Default metric: one count per stop reason seen in the trials; no keys when none were recorded."""

    name = "stop_reasons"

    def compute(self, trials: Sequence[TrialRecord], ctx: MetricContext) -> dict[str, float]:
        return _stop_counts(trials, ctx)


STOP_REASON_COUNTS: Metric = _StopReasonCounts()


class _EpochSeries:
    """Default metric: mean and final value of every custom per-epoch series (averaged over trials)."""

    name = "epoch_series"

    def compute(self, trials: Sequence[TrialRecord], ctx: MetricContext) -> dict[str, float]:
        del ctx
        out: dict[str, float] = {}
        for key in sorted({k for t in trials for k in t.epoch_series}):
            series = [s for t in trials if (s := t.epoch_series.get(key)) is not None and len(s) > 0]
            out[f"{key}_mean"] = float(np.mean([np.mean(s) for s in series]))
            out[f"{key}_final"] = float(np.mean([s[-1] for s in series]))
        return out


EPOCH_SERIES: Metric = _EpochSeries()
