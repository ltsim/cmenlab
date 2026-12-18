"""Parallel run saving full population traces alongside benchmark results in HDF5."""

from pathlib import Path

import h5py
import menzoo as mz

import cmenlab as cml

OUT = Path("examples_output")
H5_PATH = OUT / "populations.h5"

PSO = mz.get_optimizer("PSO")
GWO = mz.get_optimizer("GreyWolfOptimizer")
GA = mz.get_optimizer("GA")

prof = cml.profile(
    algorithms={"PSO": PSO, "GWO": GWO, "GA": GA},
    problems=cml.search_problems("math")[:4],
    kind="continuous",
    ndim=10,
    name="Parallel",
)

bench = cml.create(
    prof,
    epoch=30,
    population=20,
    trials=3,
    seed=42,
    save_populations=True,  # disabled by default; enable to persist full traces in HDF5
    population_dtype="float32",
    population_stride=2,  # keep every 2nd epoch
)

# mode="auto" picks multithread on free-threaded Python and multiprocess on GIL Python.
results = bench.execute(njobs=-1, mode="auto", path=H5_PATH)
print(results.to_dataframe()["mean"].unstack("algorithm"))  # problems x algorithms

with h5py.File(H5_PATH, "r") as f:
    pops = f.get("populations", f)
    print("HDF5 top-level keys:", list(f.keys()))
    print("population groups:", list(pops.keys())[:4])
