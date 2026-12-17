"""Tests for the metrics extension API (cmenlab.measures) and its wiring into compute_problem_stats."""

import math
from typing import Any, cast

import numpy as np
import pytest

from cmenlab.benchmarking.metrics import compute_problem_stats
from cmenlab.measures import DEFAULT_METRICS, MetricContext, MetricSet, TrialRecord, metric, metrics


def as_set(obj: object) -> MetricSet:
    """Type helper: `@metrics` classes are MetricSet subclasses at runtime, which mypy cannot see."""
    return cast("MetricSet", obj)


def _cell_kwargs() -> dict[str, Any]:
    return {
        "trials_fitness": [1.0, 2.0, 3.0, 4.0],
        "trials_time_s": [0.1, 0.2, 0.3, 0.4],
        "trials_nfe": [100, 100, 100, 100],
        "f_global": 2.0,
    }


def test_default_metrics_reproduce_stats_fields() -> None:
    stats = compute_problem_stats("p", "math", 2, "GGWO", **_cell_kwargs())
    assert stats.best == 1.0
    assert stats.worst == 4.0
    assert stats.mean == pytest.approx(2.5)
    assert stats.median == pytest.approx(2.5)
    assert stats.iqr == pytest.approx(1.5)
    assert stats.err_best == 0.0
    assert stats.err_mean == pytest.approx(1.0)
    assert stats.success_rate_pct == pytest.approx(25.0)
    assert stats.mean_nfe == pytest.approx(100.0)
    assert stats.mean_time_s == pytest.approx(0.25)
    # values carries every default metric, keyed by its metric name
    assert stats.values["IQR"] == pytest.approx(stats.iqr)
    assert {"best", "err_mean", "success_rate_pct", "nfe_to_target", "ert"} <= set(stats.values)
    assert "auc_norm" not in stats.values  # no convergence trajectories given -> not applicable


def test_custom_metric_appears_in_values() -> None:
    @metrics
    class Mine:
        @metric()
        def span(self, trials: list[TrialRecord], _ctx: MetricContext) -> float:
            fits = [t.fitness for t in trials]
            return max(fits) - min(fits)

        @metric("gap_pair")
        def pair(self, _trials: list[TrialRecord], _ctx: MetricContext) -> dict[str, float]:
            return {"gap_a": 1.0, "gap_b": 2.0}

    stats = compute_problem_stats("p", "math", 2, "A", **_cell_kwargs(), metric_set=as_set(Mine()))
    assert stats.values["span"] == pytest.approx(3.0)
    assert stats.values["gap_a"] == 1.0
    assert stats.values["gap_b"] == 2.0
    assert "gap_pair" not in stats.values


def test_exclude_removes_iqr() -> None:
    @metrics
    class NoIqr:
        exclude = ("IQR",)

    stats = compute_problem_stats("p", "math", 2, "A", **_cell_kwargs(), metric_set=as_set(NoIqr()))
    assert "IQR" not in stats.values
    assert math.isnan(stats.iqr)  # excluded -> NaN, never a fabricated zero
    assert stats.best == 1.0


def test_defaults_false_starts_empty() -> None:
    @metrics
    class Bare:
        defaults = False

        @metric()
        def n(self, trials: list[TrialRecord], _ctx: MetricContext) -> float:
            return float(len(trials))

    stats = compute_problem_stats("p", "math", 2, "A", **_cell_kwargs(), metric_set=as_set(Bare()))
    assert stats.values == {"n": 4.0}
    assert math.isnan(stats.err_best)
    assert math.isnan(stats.best)  # absent metric -> field default (NaN), not a computed value


def test_empty_metric_set_has_no_defaults() -> None:
    assert MetricSet.defaults is True
    assert [m.name for m in MetricSet().resolved()] == [m.name for m in DEFAULT_METRICS]


def test_custom_metric_overrides_default_by_name() -> None:
    @metrics
    class Override:
        exclude = ("best",)

        @metric("best")
        def best_plus_one(self, trials: list[TrialRecord], _ctx: MetricContext) -> float:
            return min(t.fitness for t in trials) + 1.0

    names = [m.name for m in as_set(Override()).resolved()]
    assert names.count("best") == 1
    stats = compute_problem_stats("p", "math", 2, "A", **_cell_kwargs(), metric_set=as_set(Override()))
    assert stats.values["best"] == 2.0
    assert stats.best == 2.0


def test_context_overrides_apply_from_class_attributes() -> None:
    @metrics
    class Tight:
        tol = 1.5

    # With tol=1.5 the trials with |f-2|<=1.5 (fitness 1,2,3) count as successes
    stats = compute_problem_stats("p", "math", 2, "A", **_cell_kwargs(), metric_set=as_set(Tight()))
    assert stats.success_rate_pct == pytest.approx(75.0)


def test_metric_set_is_subclassable_without_decorator() -> None:
    class Sub(MetricSet):
        exclude = ("worst",)

    values = Sub().compute_cell([TrialRecord(fitness=f) for f in (1.0, 5.0)], MetricContext(f_global=None))
    assert "worst" not in values
    assert np.isclose(values["mean"], 3.0)


def test_metric_shadowing_default_without_exclude_raises() -> None:
    with pytest.raises(ValueError, match="shadows the default metric 'best'"):

        @metrics
        class Shadow:
            @metric("best")
            def best_plus_one(self, trials: list[TrialRecord], _ctx: MetricContext) -> float:
                return min(t.fitness for t in trials) + 1.0


def test_dict_metric_returning_default_key_raises_at_compute() -> None:
    @metrics
    class DictShadow:
        @metric("extra")
        def pair(self, _trials: list[TrialRecord], _ctx: MetricContext) -> dict[str, float]:
            return {"worst": 0.0}

    with pytest.raises(ValueError, match="default metric name"):
        compute_problem_stats("p", "math", 2, "A", **_cell_kwargs(), metric_set=as_set(DictShadow()))


def test_dict_metric_returning_excluded_default_key_is_allowed() -> None:
    @metrics
    class DictOverride:
        exclude = ("worst",)

        @metric("extra")
        def pair(self, _trials: list[TrialRecord], _ctx: MetricContext) -> dict[str, float]:
            return {"worst": 0.0}

    stats = compute_problem_stats("p", "math", 2, "A", **_cell_kwargs(), metric_set=as_set(DictOverride()))
    assert stats.values["worst"] == 0.0


def test_unknown_exclude_name_raises_listing_valid_names() -> None:
    with pytest.raises(ValueError, match="unknown metric names \\['nope'\\]") as info:

        @metrics
        class Typo:
            exclude = ("nope", "IQR")

    assert "valid names" in str(info.value)
    assert "err_best" in str(info.value)


def test_metric_returning_none_omits_key() -> None:
    @metrics
    class Maybe:
        @metric()
        def maybe(self, _trials: list[TrialRecord], _ctx: MetricContext) -> float | None:
            return None

    stats = compute_problem_stats("p", "math", 2, "A", **_cell_kwargs(), metric_set=as_set(Maybe()))
    assert "maybe" not in stats.values


def test_stop_reasons_counted_and_exposed() -> None:
    stats = compute_problem_stats(
        "p",
        "math",
        2,
        "A",
        **_cell_kwargs(),
        trials_stop_reason=["fe", "epoch", "fe", ""],
    )
    assert stats.stop_reasons == {"fe": 2, "epoch": 1}
    assert stats.values["stop_fe"] == 2.0
    assert stats.values["stop_epoch"] == 1.0


def test_stop_reasons_default_empty_and_no_values_keys() -> None:
    stats = compute_problem_stats("p", "math", 2, "A", **_cell_kwargs())
    assert stats.stop_reasons == {}
    assert not [k for k in stats.values if k.startswith("stop_")]


def test_stop_reasons_recorded_without_defaults() -> None:
    @metrics
    class Bare:
        defaults = False

    stats = compute_problem_stats(
        "p", "math", 2, "A", **_cell_kwargs(), metric_set=as_set(Bare()), trials_stop_reason=["time"] * 4
    )
    assert stats.stop_reasons == {"time": 4}
    assert math.isnan(stats.best)
