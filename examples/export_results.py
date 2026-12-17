"""Multi-dimension & budget profiles exported into one consolidated Excel, CSV, split-report, and HDF5."""

from pathlib import Path

import cmenlab as cml

OUT = Path("examples_output")


@cml.benchmark(kind="continuous", ndim=(10, 30), seed=42)
class Profiles:
    algorithms = "PSO", "GA", "GWO"
    problems = cml.search_problems("math")[:2]


# Runs (10D, 30D) x ((20, 50), (50, 20)) -> 4 statistically isolated slices.
results = cml.run(Profiles, epoch=(20, 50), pop_size=(50, 20), n_trials=2)
print(cml.to_dataframe(results)["mean"].unstack("algorithm"))  # rows: (ndim, epoch, pop_size, problem)

# Every exporter consolidates all slices into ONE output per benchmark:
print(cml.export_benchmark_report(results, OUT / "report"))  # summary.xlsx, details.xlsx, convergence/*.csv
print(cml.export_benchmark_to_excel(results, OUT / "results.xlsx"))  # single workbook
print(cml.export_benchmark_to_csv(results, OUT / "csv"))  # flat directory with Dim/Epoch/Pop_Size columns

# Streaming HDF5 consolidates multi-profile traces into a single .h5 file:
saved = cml.run(Profiles, epoch=(10, 20), pop_size=20, n_trials=2, n_jobs=1, populations=OUT / "pop.h5")
print(len(saved), "profiles saved -> see", OUT / "pop.h5")
