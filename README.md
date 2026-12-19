# cmenlab

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg?style=flat-square)](https://www.gnu.org/licenses/gpl-3.0)
![PyPI - Version](https://img.shields.io/pypi/v/cmenlab?style=flat-square)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/cmenlab?style=flat-square)
![PyPI - Wheel](https://img.shields.io/pypi/wheel/cmenlab?style=flat-square)
![PyPI - Downloads](https://img.shields.io/pypi/dm/cmenlab?style=flat-square)
![Publish](https://img.shields.io/github/actions/workflow/status/ltsim/cmenlab/publish.yml?style=flat-square&logo=pypi&label=Publish)
![Testing](https://img.shields.io/github/actions/workflow/status/ltsim/cmenlab/test.yml?style=flat-square&logo=pytest&label=Testing)
![Typed](https://img.shields.io/github/actions/workflow/status/ltsim/cmenlab/type.yml?style=flat-square&logo=python&label=Typed)

**cmenlab** is a Python laboratory for reproducible benchmarking and statistical ranking of metaheuristic optimization algorithms. It brings algorithm execution, standardized problem suites, performance measurement, and reporting together under one experimental workflow.

## Description

Benchmarks follow a four-step declarative workflow (`config` -> `profile` -> `create` -> `execute`) rather than a CLI or ad-hoc scripts. Each configuration isolates a single optimization domain, fixes evaluation budgets and stopping rules, and runs independent trials under controlled seeds so results stay directly comparable across dimensions, populations, and epochs.

Use `cmenlab` when you need to compare optimizers fairly, run non-parametric hypothesis tests (Wilcoxon, Friedman, Holm-Bonferroni), inspect per-cell quality and diversity metrics, or export an entire study into a consolidated Excel, CSV, or HDF5 report.

## Dependencies

`cmenlab` relies on [`cmenpy`](https://github.com/ltsim/cmenpy) as the execution engine for implementing and running optimization algorithms, and [`menzoo`](https://github.com/ltsim/menzoo) as the library of metaheuristic optimizers. To apply benchmark tests across domains, it uses [`opfunu-core`](https://github.com/ltsim/opfunu-core) for continuous mathematical and CEC functions, [`enoppy-core`](https://github.com/ltsim/enoppy-core) for constrained engineering problems (RWCO 2020), and [`tsp-core`](https://github.com/ltsim/tsp-core) for combinatorial Traveling Salesman Problem instances.

For analysis and reporting, it uses `pandas` to structure metrics and results, `openpyxl` to generate Excel workbooks, and `h5py` (HDF5) to store run data and population traces. Optional `numba` support accelerates batch evaluations with JIT-compiled kernels.

## Installation

Requires Python 3.11 to 3.14. Version `2026a1` is an alpha pre-release on PyPI, so pass `--pre`:

```bash
pip install --pre cmenlab
```

With optional numba acceleration for `opfunu` batch kernels (first call per distinct function compiles once per process):

```bash
pip install --pre "cmenlab[numba]"
```

For development from the repository root, using [`uv`](https://github.com/astral-sh/uv):

```bash
uv sync --all-groups
```

## Quick start

```python
import cmenlab as cml
import menzoo as mz

GWO = mz.get_optimizer("GreyWolfOptimizer")
PSO = mz.get_optimizer("PSO")

cf = cml.config(
    problems=cml.search_problems("math")[:3],
    epoch=(20, 50),
    population=(50, 20),
    ndim=(2, 5, 10),
    kind="continuous",
    trials=2,
    strict_dims=False,
)

prof = cml.profile(algorithms=(GWO, PSO), config=cf, name="Demo", seed=42)
bench = cml.create(prof)
results = bench.execute(njobs=-1, mode="auto", path="results/demo.h5")
print(results.to_dataframe())
```

`results` is a `BenchmarkResults` container holding every `(ndim, epoch, population)` slice and persisted to `results/demo.h5`. Reload it later with `cml.load_benchmark_from_hdf5("results/demo.h5")` or export directly via `results.to_excel(...)`, `results.to_csv(...)`, `results.to_report(...)`, or `results.to_dataframe()`.

## Documentation

Full documentation is available at <https://ltsim.github.io/cmenlab/>. It covers configuring benchmarks with `cml.config()`, `cml.profile()`, `cml.create()`, and `Benchmark.execute()`, parallel execution modes (GIL and free-threading), problem suites (`opfunu`, CEC2005–2022, RWCO 2020, and `tsp-core`), evaluation metrics and statistical tests, and the HDF5-first reporting workflow to pandas, Excel, and CSV.

To preview the Sphinx docs locally with live reload (after `uv sync --all-groups`):

```bash
uv run sphinx-autobuild docs docs/_build/html --watch src --watch examples --ignore "*/__pycache__/*"
```

## Development

```bash
uv run pytest
uv run ruff check .
uv run ty check
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow.

## Project

[Changelog](CHANGELOG.md) · [Authors](CONTRIBUTORS.md) · [License](LICENSE.md)
