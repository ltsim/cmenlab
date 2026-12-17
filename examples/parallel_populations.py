"""Parallel run (one process per trial) saving every population to HDF5."""

from pathlib import Path

import h5py

import cmenlab as cml

OUT = Path("examples_output")


@cml.benchmark(kind="continuous", ndim=10, seed=42)
class Parallel:
    algorithms = "PSO", "GWO", "GA"
    problems = cml.search_problems("math")[:4]


result = cml.run(
    Parallel,
    epoch=30,
    pop_size=20,
    n_trials=3,
    n_jobs=-1,  # all cores; n_jobs=1 runs sequentially and gives identical results for the same seed
    populations=OUT / "populations.h5",  # written incrementally by the parent process
    population_dtype="float32",
    population_stride=2,  # keep every 2nd epoch
)
print(result.to_dataframe()["mean"].unstack("algorithm"))  # problems x algorithms

with h5py.File(OUT / "populations.h5", "r") as f:
    prob = next(iter(f))
    trial = f[prob]["GWO"]["trial_000"]
    print(prob, "positions", trial["positions"].shape, "(epochs, pop, dim)")
    print("pop_sizes", trial["pop_sizes"][:3], "best", trial["global_best_fit"][-1])
