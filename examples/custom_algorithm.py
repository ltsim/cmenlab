"""Write your own optimizer (a cmenpy template with a numba kernel), register it and compare it."""

import cmenpy as cm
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

    CATEGORY = "swarm"  # used by cml.search_optimizer(filter=...)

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


cml.ALGORITHM_REGISTRY["GaussianSearch"] = GaussianSearch


@cml.benchmark(kind="continuous", ndim=10, seed=42)
class Compare:
    algorithms = "GaussianSearch", "GWO"  # registered names are valid algorithm names
    problems = cml.search_problems("quick")[:1]


print(cml.run(Compare, epoch=50, pop_size=20, n_trials=3).to_dataframe()[["mean", "std", "friedman_rank"]])
