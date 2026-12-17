# cmenlab

**cmenlab** is a metaheuristic benchmarking library built on [`cmenpy`](https://pypi.org/project/cmenpy/) and [`menzoo`](https://pypi.org/project/menzoo/). It runs optimizers over problem suites, computes statistical, convergence and ECDF metrics, applies inference tests (Wilcoxon, Friedman, Holm-Bonferroni) and exports each benchmark into a single consolidated Excel, CSV, split-report or HDF5 output.

It connects `menzoo` optimizers (`PSO`, `GA`, `GWO`) with continuous, constrained engineering and combinatorial spaces, with no command-line interface. Add your own optimizers to `ALGORITHM_REGISTRY`. Use it as a Python library with `import cmenlab as cml`.

- **Typed & Declarative**: `@cml.benchmark(kind=..., ndim=..., seed=...)` enforces domain separation (`continuous`, `constrained`, `combinatorial`, `discrete`, `mixed`) and strict dimension checks (`cml.DimensionError`); `cml.run` executes one slice per `(ndim, epoch, pop_size)`.
- **Problems**: `opfunu` (`math`, `shifted` with `n_shifts`), all 11 IEEE CEC editions (`cec2005`–`cec2022`), `enoppy` RWCO 2020 engineering suites (`eng-chemical`, `eng-process`, `eng-mechanical`), combinatorial routing (`tsp` via `tsp-core` + `cmenpy.tours`), and custom `cml.Problem`s.
- **Extensible metrics**: `DEFAULT_METRICS` (including `ecdf_auc`), plus `@cml.metrics` and `@cml.metric` to add or replace per-cell metrics.
- **Single-document exporters**: Every exporter (`export_benchmark_to_excel`, `export_benchmark_to_csv`, `export_benchmark_report`, `export_populations_to_hdf5`) writes **one consolidated output per benchmark** combining all `(Dim, Epoch, Pop_Size)` slices.

## Installation

Requires Python 3.11 to 3.15 and [`uv`](https://github.com/astral-sh/uv).

```bash
# from the repository root
uv sync --all-groups
```

numba is an optional extra (`pip install "cmenlab[numba]"`) included in the `dev` group: expect up to a couple of seconds on first use per distinct `opfunu` function when batch-compiled, once per process.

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

## Documentation

| Page | Covers |
|---|---|
| [User guide](docs/guide.md) | Typed `@cml.benchmark`, budgets, stopping criteria, search, pandas, single-document exporters, custom metrics and algorithms |
| [Architecture & Execution Model](docs/architecture.md) | Pipeline, `cmenpy` loop & decoders, NFE caps, parallelism and deterministic seeding |
| [Problems & Benchmark Suites](docs/problems.md) | `BenchmarkKind`, `DimensionError`, `opfunu`, CEC2005–2022, RWCO 2020 (`eng-*`), `tsp-core` |
| [Evaluation metrics](docs/metrics.md) | Formulas of every metric, ECDF and statistical tests |
| [CEC specifications](docs/cec.md) | 50,000 NFE budget profiles, dimensions, multi-shift and stochastic functions |

### Serving the documentation locally

The Sphinx site (Alabaster theme) adds the API reference. Install the `docs` dependency group once:

```bash
uv sync --all-groups
```

Serve the documentation locally with live reload at <http://127.0.0.1:8000>:

```bash
uv run sphinx-autobuild docs docs/_build/html --watch src --watch examples --ignore "*/__pycache__/*"
```

Pages are rebuilt and the browser reloads when `docs/`, `src/` or `examples/` change. Use `--port 8001` if port 8000 is busy, and `Ctrl+C` to stop.

To build static HTML once (open `docs/_build/html/index.html`):

```bash
uv run sphinx-build -b html docs docs/_build/html
```

## Examples

Runnable scripts in [`examples/`](examples/) (`uv run python examples/<file>.py`; those that write output use `examples_output/`):

| File | Shows |
|---|---|
| [`quickstart.py`](examples/quickstart.py) | `@cml.benchmark` + `cml.run` over a bundled suite |
| [`custom_problem.py`](examples/custom_problem.py) | Your numba-vectorized objective as a `cml.Problem` |
| [`custom_algorithm.py`](examples/custom_algorithm.py) | Custom `@cm.template` optimizer with a numba kernel |
| [`search.py`](examples/search.py) | `search_problems` / `search_optimizer` and their filters |
| [`custom_metrics.py`](examples/custom_metrics.py) | `@cml.metrics`: inherit, add (`@cml.metric`) and exclude metrics |
| [`stop_criteria.py`](examples/stop_criteria.py) | `Stop(max_fe, max_time, max_early_stop, max_epoch)` and stop reasons |
| [`parallel_populations.py`](examples/parallel_populations.py) | `n_jobs=-1` and full populations to HDF5 |
| [`export_results.py`](examples/export_results.py) | `epoch`/`pop_size` profiles and Excel, CSV and HDF5 exporters |

## Development

```bash
uv run pytest
uv run ruff check .
uv run ty check
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and [AGENTS.md](AGENTS.md) for the repository layout.

## Project

[Changelog](CHANGELOG.md) · [Authors](CONTRIBUTORS.md) · [License](LICENSE.md)
