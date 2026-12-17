"""Quickstart: declare a typed benchmark, run across dimensions, print metrics and ECDF."""

import pandas as pd

import cmenlab as cml


@cml.benchmark(kind="continuous", ndim=(5, 10), seed=42)
class Quick:
    algorithms = "GWO", "PSO", "GA"  # first one is the reference for Wilcoxon tests
    problems = cml.search_problems("quick")  # Ackley01 & ShiftedAckley resolved at 5D and 10D


results = cml.run(Quick, epoch=(20, 40), pop_size=(40, 20), n_trials=2)
pd.options.display.float_format = "{:.3e}".format

print(
    cml.to_dataframe(results)[["mean", "std", "ecdf_auc", "friedman_rank", "wilcoxon_sign"]]
)  # MultiIndex: (ndim, epoch, pop_size, problem, algorithm)
print("Last slice Friedman ranks:\n", results[-1].ranks())
print("Last slice ECDF tail:\n", results[-1].ecdf().tail(6))
