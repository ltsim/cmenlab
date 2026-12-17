# User guide

## Running benchmarks

The snippets in this guide reuse this `Demo` benchmark:

```python
import cmenlab as cml


@cml.benchmark(kind="continuous", ndim=(2, 5), seed=42)
class Demo:
    algorithms = "PSO", "GWO"
    problems = cml.search_problems("quick")


results = cml.run(Demo, epoch=(20, 50), pop_size=(50, 20), n_trials=2)

for result in results:
    print(result.config["ndim"], result.config["epoch"], result.config["pop_size"], result.friedman_ranks)
```

- `@cml.benchmark(kind=..., ndim=..., seed=42, strict_dims=True)` works both bare and parameterized:
  - `kind`: one of the 5 `BenchmarkKind` values (`"continuous"`, `"constrained"`, `"combinatorial"`, `"discrete"`, `"mixed"`); inferred when omitted and checked against every resolved problem.
  - `ndim`: integer or sequence of integers used to materialize a lazy `ProblemQuery` per dimension. Passing `ndim` to fixed-dimension kinds (`"constrained"`, `"combinatorial"`) or incompatible dimensions raises `DimensionError` (unless `strict_dims=False`, which skips incompatible `(problem, ndim)` pairs).
  - `seed`: base random seed stored on the spec (default `42`, overridable per `cml.run(..., seed_base=...)`).
- `algorithms` are names from `ALGORITHM_REGISTRY`; `problems` is a lazy `ProblemQuery` or a sequence of `cml.Problem` objects.
- `epoch` and `pop_size` are the per-trial budgets. When both are sequences they are paired with `zip`: each `(epoch, pop_size)` pair is one **paired profile**. A scalar is repeated against the other sequence (`epoch=(20, 50), pop_size=20` produces two profiles with population 20).
- With sequences in `ndim`, `epoch`, or `pop_size`, `run` returns a list with one `BenchmarkResult` per `(ndim, epoch, pop_size)` slice; with scalars it returns a single `BenchmarkResult`.
- `n_trials` is the number of independent trials per (algorithm, problem). Trial `i` uses seed `seed_base + i`.
- `n_jobs` (default `-1`, all cores) runs every trial of every algorithm × problem combination as its own task: in `fork` processes. Where `fork` does not exist (Windows), the run is sequential. `n_jobs=1` runs sequentially.

## Stopping criteria

```python
@cml.benchmark
class Limited:
    algorithms = "GWO",
    problems = cml.search_problems("quick", ndim=10)
    stop = cml.Stop(max_fe=5000, max_time=30.0, max_early_stop=100)


results = cml.run(Limited, epoch=50, pop_size=20, n_trials=3)
```

`Stop(max_epoch=…, max_fe=…, max_time=…, max_early_stop=…)` requires at least one criterion; the first one met ends the trial. `max_early_stop` counts consecutive epochs without improvement of the global best. If `stop` does not define `max_fe`, `run` adds the exact cap `(epoch + 1) × pop_size`: the initial population plus `epoch` full epochs of a fixed-size optimizer. Profiles with the same `epoch × pop_size` then differ by one population of evaluations; for one shared budget (the CEC MaxFES convention) pass `stop=Stop(max_fe=...)`. `run(..., stop=…)` accepts a `Stop` or a dictionary with the same keys and overrides the class attribute `stop`. Beware: `max_epoch` also caps the profile with the most epochs.

## Population trajectories (HDF5)

```python
results = cml.run(
    Demo,
    epoch=(20, 50),
    pop_size=(50, 20),
    n_trials=2,
    populations="output/populations.h5",  # one consolidated file per benchmark
    population_stride=5,                  # store every 5th epoch
)
```

A benchmark writes a single consolidated `.h5` file at the given path across all `(ndim, epoch, pop_size)` slices. With `populations=`, `BenchmarkResult.population_traces` stays empty because the trajectories are written to disk during the run.

For results of `BenchmarkRunner(save_populations=True)` (low-level use), `export_populations_to_hdf5(results, "output/populations.h5")` writes the same single `.h5` file. Do not call it on `cml.run` results obtained without `populations=`: the file would be empty.

Each HDF5 file uses the hierarchy `/<problem>/<algorithm>/trial_000/` with datasets `positions` `(epochs, pop_size, ndim)`, `pop_sizes`, `global_best_fit`, and `nfe`, plus root attributes (`run_id`, `created_at`, `git_sha`, `suite`, `epoch`, `pop_size`, `n_trials`, `seed_base`, `exact_nfe`, `stop`, `algorithms`) and per-trial attributes (`seed`, `best_fitness`, `runtime_s`, `nfe`, `stop_reason`):

```python
import h5py

with h5py.File("output/populations.h5", "r") as f:
    trial = f["Opfunu_Ackley01_10D/GWO/trial_000"]
    positions = trial["positions"][:]
    best_curve = trial["global_best_fit"][:]
```

## Maximisation problems

Problems are minimised by default. Declare a maximisation with `sense="max"`:

```python
import numpy as np

import cmenlab as cml

peak = cml.Problem(
    name="peak",
    fn=lambda x: -float(np.sum(x**2)),
    low=[-5.0] * 3,
    up=[5.0] * 3,
    sense="max",
)
```

Optimizers always minimise: the lab negates the objective for them and reports values in the problem's own sense.
`best`, `worst`, `auc_norm`, the Friedman ranks, the Wilcoxon signs and the Excel highlighting then treat a higher fitness as better. Reported means are not negated, and a suite may mix both senses.

## Searching problems and optimizers

```python
import cmenlab as cml

cml.search_problems("math")                               # lazy ProblemQuery (37 scalable opfunu)
cml.search_problems("math", "cec2019")                    # combine compatible continuous groups
cml.search_problems("shifted", ndim=10)                   # eager list[Problem] at 10-D
cml.search_problems("cec2014", ndim=[10, 30])             # CEC2014 at 10-D and 30-D
cml.search_problems("eng-chemical", "eng-process")        # RWCO 2020 sub-groups (eng-mechanical, eng)
cml.search_problems("tsp")                                # combinatorial TSP (tsp-core + cmenpy.tours)
cml.search_problems("quick")                              # small subset for smoke tests
cml.search_optimizer("all", filter="swarm")               # ['PSO', 'GWO']
cml.search_optimizer("GWO")                               # ['GWO']
```

- `search_problems(*groups, *, filter=None, ndim=None, names=None, exclude=None, strict_dims=True, path=None)`:
  - `*groups` accepts `"math"`, `"shifted"`, `"cec"` / `"cec2005"`–`"cec2022"`, `"eng"`, `"eng-chemical"`, `"eng-process"`, `"eng-mechanical"`, `"tsp"`, `"quick"`. Mixing incompatible domains (e.g. continuous `"math"` with constrained `"eng"` or combinatorial `"tsp"`) raises `ValueError`.
  - When `ndim=None` (default), returns a lazy slicable `ProblemQuery` resolved per dimension by `@cml.benchmark`; when `ndim` is an `int` or sequence of `int`, resolves eagerly to `list[Problem]`.
  - `strict_dims=True` (default) raises `DimensionError` on incompatible `(problem, ndim)` pairs (e.g. `opfunu` with `ndim < 2`, `LennardJones` outside `[6, 60]`, `CEC2019` `F1`/`F2`/`F3` at `ndim=10`, or passing `ndim` to fixed-dimension `"eng"`/`"tsp"` groups); `strict_dims=False` skips incompatible functions.
  - `path` loads `.tsp`/`.atsp` files from a directory for `"tsp"`; `exclude` drops named problems; legacy `filter` accepts `"math"`, `"cec"`, `"eng"`, `"tsp"`, or `None`.
- `search_optimizer(name="all", *, filter=None)`: `filter` accepts `"swarm"`, `"evolutionary"`, `"physics"`, `"math"` or `"bio"`. The category is the optimizer's `CATEGORY` class attribute.

Algorithms available in `ALGORITHM_REGISTRY` (provided by `menzoo`): `PSO`, `GA`, `GWO`.

## pandas

Every result converts to pandas DataFrames, so you can analyze, plot or export it your own way:

```python
result = cml.run(Demo, epoch=50, pop_size=20, n_trials=3)

result.to_dataframe()         # one row per (problem, algorithm): all metrics, custom ones and the ranking
result.trials_dataframe()     # one row per trial: problem, algorithm, trial, seed, fitness, time_s, nfe
result.ranks()                # Series with the mean Friedman rank, best first
result.ecdf()                 # empirical cumulative distribution of target hits over NFE
cml.convergence_frame(result) # mean trajectory: problem, algorithm, epoch, nfe, mean_best_fitness, diversity
cml.ecdf_frame(result)        # same as result.ecdf()
cml.to_dataframe(results)     # list of profiles -> one DataFrame indexed by (epoch, pop_size, problem, algorithm)
```

Custom metrics (`@cml.metric`) are regular columns, and those not computed stay `NaN`.
`stop_reasons` is a `cause:count` string (e.g. `fe:3`), and `wilcoxon_p` / `wilcoxon_sign` compare against the reference algorithm.
The Excel/CSV/HDF5 exporters keep writing the same files.

## Exporters

```python
from cmenlab import export_benchmark_report, export_benchmark_to_csv, export_benchmark_to_excel

report = export_benchmark_report(results, "output/report")             # one split report dir per benchmark
excel_path = export_benchmark_to_excel(results, "output/benchmark.xlsx")  # one .xlsx workbook per benchmark
tables = export_benchmark_to_csv(results, "output/csv")                # one flat CSV dir per benchmark
```

- All exporters (`export_benchmark_to_excel`, `export_benchmark_to_csv`, `export_populations_to_hdf5`, and `export_benchmark_report`) consolidate a single `BenchmarkResult` or a sequence of `(ndim, epoch, pop_size)` slice results from a benchmark into **one output per benchmark**: one `.xlsx` file, one flat CSV directory, one `.h5` file, or one split report directory.
- `export_benchmark_report(result, output_dir, highlight="both")` (recommended for large experiments): writes `summary.xlsx` (summary, rankings, Wilcoxon, run info and the ranking chart), `details.xlsx` (detailed metrics) and `convergence/<problem>.csv` (every epoch of every algorithm, one file per problem) directly in `output_dir`. Returns `{"summary", "details", "convergence"}` paths. The per-problem convergence charts are only in the single workbook.
- `export_benchmark_to_excel(result, output_path, highlight="both", charts=...)`: writes one styled `.xlsx` workbook with sheets *Summary Comparison*, *Statistical Rankings*, *Wilcoxon Analysis*, *Detailed Metrics*, *Convergence Trajectories*, *Benchmark Info* and *Charts*. `output_path` must end in `.xlsx`; the legacy `.xls` format is not supported.
- `export_benchmark_to_csv(result, output_dir)`: writes `detailed_metrics.csv`, `friedman_rankings.csv`, `wilcoxon_analysis.csv`, `trial_results.csv` and `ecdf.csv` directly into `output_dir`.
- `export_populations_to_hdf5` follows the same single-document pattern (see [Population trajectories](#population-trajectories-hdf5)).

### Excel report

- *Summary Comparison* has one row per problem with numeric `Mean`, `Std` and `Rank` columns per algorithm and, per competitor, `Sig` and `Sig Holm` (`+` the reference is significantly better, `-` worse, `=` no significant difference). Below it are the win/tie/loss counts, the number of problems where each algorithm is uniquely best and the Friedman mean rank.
- The data tables are native Excel tables, so they can be filtered and sorted.
- Rank and summary cells are Excel formulas: they have **no stored value until a spreadsheet application opens and saves the file**. Reading the workbook with `openpyxl` or `pandas` gives no results for them; use `result.to_dataframe()` or the CSV exporter instead.
- The best mean of each row is marked by conditional formatting. `highlight` chooses bold text (`"bold"`), a green background (`"fill"`) or `"both"` (default); any other value raises `ValueError`.
- Algorithms tied on mean rank share a position in *Statistical Rankings*, which highlights the best algorithm rather than the reference one. With two algorithms, its omnibus block is a Wilcoxon test on the problem means.
- *Charts* holds native Excel charts: Friedman mean rank and, per problem, convergence (logarithmic when all values are positive), diversity and one exploration/exploitation chart per algorithm. Select them with `charts=("ranking", "convergence", "diversity", "exploration")` (the default); pass `"ecdf"` to include ECDF curves, or `charts=()` to omit the sheet. The curves use the 25 sampled points of *Convergence Trajectories*. With many problems the sheet grows quickly (1 + problems × (2 + algorithms) charts).
- *Benchmark Info* records the software versions (`cmenlab`, `cmenpy`, `menzoo`, `numpy`, Python, git state), the stop rule (`(epoch + 1) × pop_size` when `max_fe` is unset), the diversity metric definition, the constraint handling summary and the per-trial export status.

## Extending the metrics

By default every cell (algorithm × problem) computes `DEFAULT_METRICS`. A `@cml.metrics` class inherits those metrics and can modify them:

```python
from collections.abc import Sequence

import cmenlab as cml
from cmenlab.measures import MetricContext, TrialRecord


@cml.metrics
class FinalGap:
    ref_algo = "GWO"        # reference for Wilcoxon and Friedman
    tol = 1e-8              # success tolerance

    @cml.metric("final_gap")
    def final_gap(self, trials: Sequence[TrialRecord], ctx: MetricContext) -> float:
        """Mean best fitness minus the known optimum."""
        optimum = ctx.f_global if ctx.f_global is not None else 0.0
        return sum(t.fitness - optimum for t in trials) / len(trials)


@cml.metrics
class GapOnly:
    defaults = False       # no default metrics
    exclude = ("IQR",)     # with defaults=True, drops those default metrics


@cml.metrics
class OwnBest:
    exclude = ("best",)    # required to replace the default metric "best"

    @cml.metric("best")
    def best(self, trials: Sequence[TrialRecord], ctx: MetricContext) -> float:
        return min(t.fitness for t in trials)


result = cml.run(Demo, metrics=FinalGap, epoch=20, pop_size=20, n_trials=2)
stats = result.stats["Opfunu_Ackley01_10D"]["GWO"]
print(stats.values["final_gap"])
```

- `defaults = False` starts with no default metrics; `exclude = (names,)` removes default metrics. The names in `exclude` must be default metrics; otherwise `ValueError` is raised when the class is defined.
- A `@cml.metric(name)` method whose name matches a default metric replaces it only if that name is in `exclude`; otherwise `ValueError` is raised. A method returns a `float`, a `dict[str, float]` or `None` (not applicable, no value).
- `ref_algo`, `tol` and `feas_tol` override the context when they are not `None`.
- The values of each cell end up in `ProblemAlgorithmStats.values`; the exporters add columns from them.

The default metric names are those of `cmenlab.measures.DEFAULT_METRICS` (`best`, `worst`, `mean`, `median`, `std`, `IQR`, `err_best`, `err_mean`, `err_median`, `err_std`, `success_rate_pct`, `nfe_to_target`, `ert`, `auc_norm`, `ecdf_auc`, `mean_nfe`, `mean_time_s`, `mean_diversity`, `final_diversity`, `mean_exploration_pct`, `mean_exploitation_pct`, `stagnation_epochs`, `pop_std_final`, `x_err_mean`, `feas_rate_pct`, `mean_cv`).

### Per-epoch metrics

`epoch_metrics` maps a name to `fn(positions, fitness) -> float`, called once per epoch. numba-compiled functions work well. Each series is summarised per cell in the columns `<name>_mean` and `<name>_final`.

```python
import numba as nb


@nb.njit
def fit_spread(positions, fitness):
    return fitness.max() - fitness.min()


result = cml.run(Demo, epoch_metrics={"fit_spread": fit_spread}, epoch=30, pop_size=20)
result.to_dataframe()[["fit_spread_mean", "fit_spread_final"]]
```

## Using opfunu and enoppy objects directly

`opfunu-core` and `enoppy-core` objects can go straight into `problems`; they are converted with `cml.problem(obj)` (a `cml.Problem` passes through unchanged). The category, known optimum and, for enoppy, the constraint violation are set automatically, and the known upstream enoppy defects are repaired.

```python
from enoppy.paper_based.rwco_2020 import WeldedBeamDesignProblem
from opfunu.name_based import Ackley01


@cml.benchmark
class Mixed:
    algorithms = "PSO", "GWO"
    problems = [Ackley01(ndim=10), WeldedBeamDesignProblem(), *cml.search_problems("quick")]
```

Objects are recognised by their attributes (`lb`, `ub`, `evaluate`; enoppy ones also have `get_cons`). Default names are `Opfunu_<Class>_<D>D` and `Enoppy_<Class>_<D>D`; pass `cml.problem(obj, name=…)` to choose another.

## Custom algorithm

An optimizer is a `@cm.template` class with `initialize(self, ctx)` and `evolve(self, e, ctx)`; put the numeric work in `@cm.precompile` kernels inside a `@cm.module` mixin. Rules:

- Always minimise (the lab negates maximisation problems).
- `e` starts at 0 and `ctx.epochs` is the horizon.
- Use per-dimension bounds: `ctx.bounds.lows`, `ups`, `sample(ctx.rng, n)` and `clip(x)`.
- Draw random numbers from `ctx.rng` so seeds reproduce.

Register it **before** declaring the `@cml.benchmark` class, because names are validated at decoration time:

```python
cml.ALGORITHM_REGISTRY["GaussianSearch"] = GaussianSearch


@cml.benchmark
class WithOwn:
    algorithms = "GaussianSearch", "GWO"
    problems = cml.search_problems("quick", ndim=10)[:1]
```

Built-in optimizers (`PSO`, `GA`, `GWO`) live in `menzoo` and follow the same `@cm.template` contract; `search_optimizer` inspects their `CATEGORY` attribute (or `menzoo.describe_optimizer(...).taxonomy`). The full custom optimizer example is in `examples/custom_algorithm.py`.

See also [Architecture & Execution Model](architecture.md) and [Problems & Benchmark Suites](problems.md).

## Custom problem

`cml.Problem(name=…, fn=…, low=…, up=…)` takes the metadata directly: `category`, `f_global`, `x_global`, `violation` and `sense`. With `vectorized=True`, `fn` receives the whole `(pop, ndim)` block and returns `(pop,)`; see `examples/custom_problem.py` for a numba `guvectorize` objective.
