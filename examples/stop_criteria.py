"""Stopping criteria: epochs, function evaluations, wall time and early stopping (any one ends the run)."""

import cmenlab as cml

problems = cml.search_problems("quick", ndim=5)[:1]


@cml.benchmark(kind="continuous", seed=42)
class Default:  # no `stop`: exact budget of (epoch + 1) * pop_size evaluations
    algorithms = "GWO", "GA"
    problems = problems


@cml.benchmark(kind="continuous", seed=42)
class Limited:
    algorithms = "GWO", "GA"
    problems = problems
    stop = cml.Stop(max_fe=400, max_early_stop=5)  # whichever fires first; a plain dict also works


cols = ["mean", "mean_nfe", "stop_reasons"]
print(cml.run(Default, epoch=50, pop_size=20, n_trials=3).to_dataframe()[cols])
print(
    cml.run(Limited, epoch=50, pop_size=20, n_trials=3).to_dataframe()[cols]
)  # fewer evaluations; stop = fe

# The cause of every stop (epoch | fe | time | early_stop) is the `stop_reasons` column, per cell.
# Override per call: stop=cml.Stop(max_time=2.0)  (seconds, checked once per epoch)
