"""Stopping criteria: epochs, function evaluations, wall time and early stopping (any one ends the run)."""

import menzoo as mz

import cmenlab as cml

GWO = mz.get_optimizer("GreyWolfOptimizer")
GA = mz.get_optimizer("GA")

prof = cml.profile(
    algorithms={"GWO": GWO, "GA": GA},
    problems=cml.search_problems("quick", ndim=5)[:1],
    kind="continuous",
    name="StopDemo",
)

# No `stop`: exact budget of (epoch + 1) * population evaluations.
default_bench = cml.create(prof, epoch=50, population=20, trials=3, seed=42)
# Whichever fires first; a plain dict also works.
limited_bench = cml.create(
    prof,
    epoch=50,
    population=20,
    trials=3,
    seed=42,
    stop=cml.Stop(max_fe=400, max_early_stop=5),
)

cols = ["mean", "mean_nfe", "stop_reasons"]
print(default_bench.execute().to_dataframe()[cols])
print(limited_bench.execute().to_dataframe()[cols])  # fewer evaluations; stop = fe

# The cause of every stop (epoch | fe | time | early_stop) is the `stop_reasons` column, per cell.
# Pass stop=cml.Stop(max_time=2.0) to limit wall time in seconds (checked once per epoch).
