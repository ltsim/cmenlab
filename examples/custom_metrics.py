"""Metrics: defaults are inherited; add your own, exclude some, or override one by name."""

from collections.abc import Sequence

import menzoo as mz
import numba as nb
import numpy as np

import cmenlab as cml
from cmenlab.measures import MetricContext, TrialRecord


@cml.metrics
class MyMetrics:
    ref_algo = "GWO"  # Wilcoxon/post-hoc reference
    tol = 1e-8  # success threshold on the error to the optimum
    exclude = ("IQR",)  # drop a default metric

    @cml.metric("final_gap")
    def final_gap(self, trials: Sequence[TrialRecord], ctx: MetricContext) -> float:
        """Mean best fitness minus the known optimum, per (problem, algorithm)."""
        optimum = ctx.f_global if ctx.f_global is not None else 0.0
        return sum(t.fitness - optimum for t in trials) / len(trials)

    @cml.metric()  # a dict stores one value per key; returning None omits them
    def spread(self, trials: Sequence[TrialRecord], ctx: MetricContext) -> dict[str, float]:  # noqa: ARG002
        fits = [t.fitness for t in trials]
        return {"fit_min": min(fits), "fit_max": max(fits)}


@nb.njit
def fit_spread(positions: np.ndarray, fitness: np.ndarray) -> float:  # noqa: ARG001
    """Best-to-worst fitness gap of each epoch."""
    return float(fitness.max() - fitness.min())


PSO = mz.get_optimizer("PSO")
GWO = mz.get_optimizer("GreyWolfOptimizer")

cf = cml.config(
    problems=cml.search_problems("quick")[:2],
    epoch=30,
    population=20,
    ndim=5,
    kind="continuous",
    trials=3,
    metrics=MyMetrics,
    epoch_metrics={"fit_spread": fit_spread},
)
prof = cml.profile(algorithms={"PSO": PSO, "GWO": GWO}, config=cf, name="Bench", seed=42)
bench = cml.create(prof)
results = bench.execute()
frame = results.to_dataframe()  # custom metrics are regular columns
print(frame[["mean", "final_gap", "fit_min", "fit_max"]])
print(frame[["fit_spread_mean", "fit_spread_final"]])  # per-epoch series summarised per cell
print("IQR column present?", "iqr" in frame.columns and frame["iqr"].notna().any())  # False: excluded
