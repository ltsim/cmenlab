# cmenlab

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg?style=flat-square)](https://www.gnu.org/licenses/gpl-3.0)
![PyPI - Version](https://img.shields.io/pypi/v/cmenlab?style=flat-square)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/cmenlab?style=flat-square)
![PyPI - Wheel](https://img.shields.io/pypi/wheel/cmenlab?style=flat-square)
![PyPI - Downloads](https://img.shields.io/pypi/dm/cmenlab?style=flat-square)
![Publish](https://img.shields.io/github/actions/workflow/status/ltsim/cmenlab/publish.yml?style=flat-square&logo=pypi&label=Publish)
![Testing](https://img.shields.io/github/actions/workflow/status/ltsim/cmenlab/test.yml?style=flat-square&logo=pytest&label=Testing)
![Typed](https://img.shields.io/github/actions/workflow/status/ltsim/cmenlab/type.yml?style=flat-square&logo=python&label=Typed)

**cmenlab** benchmarks metaheuristic optimizers on top of [`cmenpy`](https://pypi.org/project/cmenpy/), [`menzoo`](https://pypi.org/project/menzoo/), and [`tsp-core`](https://pypi.org/project/tsp-core/). There is no CLI—you declare a benchmark class in Python (`import cmenlab as cml`), run trials across dimensions and `(epoch, pop_size)` budgets, compute per-cell metrics and hypothesis tests (Wilcoxon rank-sum, Friedman, Holm-Bonferroni), and write the whole run to one consolidated Excel, CSV, split-report, or HDF5 output.

Built-in optimizers (`PSO`, `GA`, `GWO`) come from `menzoo`, and custom `@cm.template` optimizers plug into `ALGORITHM_REGISTRY`. Benchmark domains stay strictly separated: `@cml.benchmark(kind=..., ndim=...)` enforces `BenchmarkKind` (`continuous`, `constrained`, `combinatorial`, `discrete`, `mixed`) and raises `cml.DimensionError` when a dimension does not match the suite (`opfunu`, `CEC2005`–`CEC2022`, `enoppy` RWCO 2020, or `tsp-core`).

## Installation

Requires Python 3.11 to 3.14 and [`uv`](https://github.com/astral-sh/uv). From the repository root:

```bash
uv sync --all-groups
```

Optional numba acceleration (`pip install "cmenlab[numba]"`, already in the `dev` group) compiles batch kernels for `opfunu` once per process, which adds a couple of seconds on the first call to each distinct function.

## Quick start

```python
import cmenlab as cml


@cml.benchmark(kind="continuous", ndim=(2, 5, 10), seed=42, strict_dims=False)
class Demo:
    algorithms = "PSO", "GWO"
    problems = cml.search_problems("math")[:3]


results = cml.run(Demo, epoch=(20, 50), pop_size=(50, 20), n_trials=2)

for result in results:
    print(result.config.get("ndim"), result.config["epoch"], result.config["pop_size"], result.friedman_ranks)
```

`results` contains one `BenchmarkResult` per `(ndim, epoch, pop_size)` slice. Passing any result list to `export_benchmark_to_excel`, `export_benchmark_to_csv`, `export_benchmark_report`, or `export_populations_to_hdf5` consolidates all slices into a single document.

## Documentation

| Page | Covers |
|---|---|
| [User guide](docs/guide.md) | `@cml.benchmark`, budgets, stopping criteria, search, pandas views, exporters, custom metrics and algorithms |
| [Architecture & Execution Model](docs/architecture.md) | Pipeline, `cmenpy` loop & decoders, NFE caps, parallelism and deterministic seeding |
| [Problems & Benchmark Suites](docs/problems.md) | `BenchmarkKind`, `DimensionError`, `opfunu`, CEC2005–2022, RWCO 2020 (`eng-*`), `tsp-core` |
| [Evaluation metrics](docs/metrics.md) | Formulas for quality, cost, ECDF, diversity and statistical tests |
| [CEC specifications](docs/cec.md) | 50,000 NFE budget profiles, dimension rules, multi-shift and stochastic functions |

To serve the Sphinx docs locally with live reload at <http://127.0.0.1:8000> (requires the `docs` group from `uv sync --all-groups`):

```bash
uv run sphinx-autobuild docs docs/_build/html --watch src --watch examples --ignore "*/__pycache__/*"
```

Pass `--port 8001` if port 8000 is busy, or build static HTML once into `docs/_build/html/index.html` with `uv run sphinx-build -b html docs docs/_build/html`.

## Development

```bash
uv run pytest
uv run ruff check .
uv run ty check
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and [AGENTS.md](AGENTS.md) for the repository layout.

## Project

[Changelog](CHANGELOG.md) · [Authors](CONTRIBUTORS.md) · [License](LICENSE.md)
