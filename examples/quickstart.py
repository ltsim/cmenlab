"""Quickstart: configure, profile, create a benchmark, execute across dimensions, print metrics and ECDF."""

import menzoo as mz
import pandas as pd

import cmenlab as cml

GWO = mz.get_optimizer("GreyWolfOptimizer")
PSO = mz.get_optimizer("PSO")
GA = mz.get_optimizer("GA")

cf = cml.config(
    problems=cml.search_problems("quick"),  # Ackley01 & ShiftedAckley resolved at 5D and 10D
    epoch=(20, 40),
    population=(40, 20),
    ndim=(5, 10),
    kind="continuous",
    trials=2,
)
prof = cml.profile(
    algorithms={"GWO": GWO, "PSO": PSO, "GA": GA},  # first one is the reference for Wilcoxon tests
    config=cf,
    name="Quick",
    seed=42,
)
bench = cml.create(prof)
results = bench.execute(njobs=-1)
pd.options.display.float_format = "{:.3e}".format

print(
    results.to_dataframe()[["mean", "std", "ecdf_auc", "friedman_rank", "wilcoxon_sign"]]
)  # MultiIndex: (ndim, epoch, pop_size, problem, algorithm)
print("Last slice Friedman ranks:\n", results[-1].ranks())
print("Last slice ECDF tail:\n", results[-1].ecdf().tail(6))
