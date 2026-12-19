"""HDF5-first workflow: persist multi-profile results, reload them, and export to pandas/Excel/CSV."""

from pathlib import Path

import menzoo as mz

import cmenlab as cml

OUT = Path("examples_output")
H5_PATH = OUT / "profiles.h5"

PSO = mz.get_optimizer("PSO")
GA = mz.get_optimizer("GA")
GWO = mz.get_optimizer("GreyWolfOptimizer")

cf = cml.config(
    problems=cml.search_problems("math")[:2],
    epoch=(20, 50),
    population=(50, 20),
    ndim=(10, 30),
    kind="continuous",
    trials=2,
)
prof = cml.profile(
    algorithms={"PSO": PSO, "GA": GA, "GWO": GWO},
    config=cf,
    name="Profiles",
    seed=42,
)

# Runs (10D, 30D) x ((20, 50), (50, 20)) -> 4 statistically isolated slices, saved directly to HDF5.
bench = cml.create(prof)
results = bench.execute(njobs=-1, path=H5_PATH)
print(len(results), "profiles saved ->", H5_PATH)

# Reload later without re-running the optimizers:
loaded = cml.load_benchmark_from_hdf5(H5_PATH)
print(loaded.to_dataframe()["mean"].unstack("algorithm"))  # rows: (ndim, epoch, pop_size, problem)

# Export directly from the reloaded BenchmarkResults:
print(loaded.to_excel(OUT / "results.xlsx"))  # single workbook
print(loaded.to_csv(OUT / "csv"))  # flat directory with Dim/Epoch/Pop_Size columns
print(loaded.to_report(OUT / "report"))  # summary.xlsx, details.xlsx, convergence/*.csv
