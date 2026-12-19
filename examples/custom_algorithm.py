"""Write your own optimizer (a cmenpy template with a numba kernel) and pass it straight to profile()."""

import cmenpy as cm
import menzoo as mz
import numpy as np
from cmenpy.context import Context

import cmenlab as cml


@cm.module
class Kernels:
    @cm.precompile  # ty: ignore[dynamic-function-decorator-return]
    def perturb(best: np.ndarray, noise: np.ndarray, scale: np.ndarray) -> np.ndarray:
        """``best + scale * noise`` for every row of ``noise``."""
        out = np.empty_like(noise)
        for i in range(noise.shape[0]):
            for j in range(noise.shape[1]):
                out[i, j] = best[j] + scale[j] * noise[i, j]
        return out


@cm.template
class GaussianSearch(Kernels):
    """Gaussian noise around the best solution, shrinking over the run; greedy selection."""

    sigma: cm.Argument[float, (1e-9, 10.0), 0.1]  # ty: ignore[invalid-type-form]

    def initialize(self, ctx: Context) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        pop.compute << ctx.bounds.sample(ctx.rng, pop.size)

    def evolve(self, e: int, ctx: Context) -> None:
        pop = cm.PopulationSwarm(ctx.buff)
        x = np.array(cm.cast(pop.X), dtype=float)
        best = x[int(np.argmin(np.array(cm.cast(pop.F), dtype=float)))]  # the lab always minimises
        low, up = ctx.bounds.lows, ctx.bounds.ups
        scale = self.sigma * (1.0 - e / ctx.epochs) * (up - low)
        candidates = self.perturb(best, ctx.rng.standard_normal(x.shape), scale)
        children = cm.PopulationSwarm(ctx.buff.snapshot)
        children.compute << ctx.bounds.clip(candidates)
        improved = np.array(cm.cast(children.F), dtype=float) < np.array(cm.cast(pop.F), dtype=float)
        pop.assign[improved] << children.access[improved]  # ty: ignore[invalid-argument-type]


GWO = mz.get_optimizer("GreyWolfOptimizer")

cf = cml.config(
    problems=cml.search_problems("quick")[:1],
    epoch=50,
    population=20,
    ndim=10,
    kind="continuous",
    trials=3,
)
prof = cml.profile(
    algorithms=(GaussianSearch, GWO),  # or {"GaussianSearch": GaussianSearch, "GWO": GWO}
    config=cf,
    name="Compare",
    seed=42,
)
bench = cml.create(prof)
results = bench.execute()
print(results.to_dataframe()[["mean", "std", "friedman_rank"]])
