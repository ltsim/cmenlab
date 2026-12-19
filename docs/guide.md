# User guide

## Running benchmarks

The snippets in this guide reuse this `demo_config` and `demo_profile`:

```python
import menzoo as mz

import cmenlab as cml

PSO = mz.get_optimizer("PSO")
GWO = mz.get_optimizer("GreyWolfOptimizer")

demo_config = cml.config(
    problems=cml.search_problems("quick"),
    epoch=(20, 50),
    population=(50, 20),
    ndim=(2, 5),
    kind="continuous",
    trials=2,
)
demo_profile = cml.profile(algorithms={"PSO": PSO, "GWO": GWO}, config=demo_config, name="Demo", seed=42)
bench = cml.create(demo_profile)
results = bench.execute(njobs=-1, path="output/demo.h5")

for result in results:
    print(result.config["ndim"], result.config["epoch"], result.config["pop_size"], result.friedman_ranks)
```

The declarative API separates four distinct roles:

1. **`cml.config(...)` -> `BenchmarkConfig`** (experimental protocol & domain): validates and freezes `problems`, `epoch`, `population`, `ndim`, `kind`, `trials`, `stop`, `metrics`, `epoch_metrics`, `exact_nfe`, and `strict_dims`. `kind` selects one of the five `BenchmarkKind` domains (`"continuous"`, `"constrained"`, `"combinatorial"`, `"discrete"`, `"mixed"`); when omitted, it is inferred from the problems and checked across every resolved problem. `ndim` takes an integer or sequence of integers to materialize a lazy `ProblemQuery` per dimension. Passing `ndim` to fixed-dimension kinds (`"constrained"`, `"combinatorial"`) or an unsupported dimension raises `DimensionError`, unless `strict_dims=False` skips incompatible `(problem, ndim)` pairs. `problems` accepts a lazy `ProblemQuery` or a sequence of `cml.Problem` objects (or raw `opfunu`/`enoppy`/`tsplib` objects).
2. **`cml.profile(algorithms, config, *, name="Benchmark", seed=42)` -> `BenchmarkProfile`** (algorithms, name, and seed): binds a sequence or mapping of optimizer templates (from `menzoo.get_optimizer(...)` or custom `@cm.template` classes), a run name, and a base seed to a reusable `BenchmarkConfig`. Trial `i` receives seed `seed + i`.
3. **`cml.create(bench_profile, *, save_populations=False, population_dtype="float32", population_stride=1)` -> `Benchmark`** (executor & population recording policy): validates runner settings and configures whether population trajectories are recorded.
4. **`bench.execute(*, njobs=-1, mode="auto", path=None, verbose=False)` -> `BenchmarkResults`** (runtime parallelism & HDF5 persistence): executes every `(ndim, epoch, population)` slice and optionally persists the results to HDF5.

In `cml.config()`, `epoch` and `population` set the per-trial budget. Passing sequences to both pairs them via `zip`, creating one **paired profile** per `(epoch, population)` pair; a scalar is broadcast against the other sequence (`epoch=(20, 50), population=20` runs two profiles with population 20). `execute()` always returns a `BenchmarkResults` sequence containing one `BenchmarkResult` per `(ndim, epoch, population)` slice.

`trials` sets the number of independent trials per `(algorithm, problem)` pair. `execute(njobs=-1, mode="auto")` selects `"multithread"` on free-threaded Python and `"multiprocess"` on GIL Python (`mode` accepts `"auto" | "single" | "multithread" | "multiprocess"`). In `"multithread"` and `"multiprocess"` modes, `cmenpy` `parallel=False` is set automatically.

## Stopping criteria

```python
limited_config = cml.config(
    problems=cml.search_problems("quick", ndim=10),
    epoch=50,
    population=20,
    kind="continuous",
    trials=3,
    stop=cml.Stop(max_fe=5000, max_time=30.0, max_early_stop=100),
)
limited_profile = cml.profile(algorithms=(GWO,), config=limited_config, name="Limited", seed=42)
results = cml.create(limited_profile).execute()
```

`Stop(max_epoch=…, max_fe=…, max_time=…, max_early_stop=…)` requires at least one criterion; the first one met ends the trial. `max_early_stop` counts consecutive epochs without improvement of the global best. If `stop` does not define `max_fe`, `BenchmarkRunner` adds the exact cap `(epoch + 1) × population`: the initial population plus `epoch` full epochs of a fixed-size optimizer. Profiles with the same `epoch × population` then differ by one population of evaluations; for one shared budget (the CEC MaxFES convention) pass `stop=cml.Stop(max_fe=...)`. `stop=` accepts a `Stop` or a dictionary with the same keys. Beware: `max_epoch` also caps the profile with the most epochs.

## HDF5 persistence and population trajectories

```python
bench = cml.create(
    demo_profile,
    save_populations=True,  # disabled by default
    population_stride=5,    # store every 5th epoch
)
results = bench.execute(njobs=-1, path="output/populations.h5")

# Reload later without re-running optimizers:
loaded = cml.load_benchmark_from_hdf5("output/populations.h5")
```

Passing `path=` to `execute()` writes a single consolidated `.h5` file across all `(ndim, epoch, population)` slices and clears in-memory `population_traces` to keep RAM usage low. `save_populations=False` by default; pass `save_populations=True` (along with `population_dtype` and `population_stride`) to `cml.create()` to persist full population trajectories alongside the benchmark results.

For low-level `BenchmarkRunner(save_populations=True)` results, `export_populations_to_hdf5(results, "output/populations.h5")` writes population traces directly.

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
import menzoo as mz

import cmenlab as cml

cml.search_problems("math")                               # lazy ProblemQuery (37 scalable opfunu)
cml.search_problems("math", "cec2019")                    # combine compatible continuous groups
cml.search_problems("shifted", ndim=10)                   # eager list[Problem] at 10-D
cml.search_problems("cec2014", ndim=[10, 30])             # CEC2014 at 10-D and 30-D
cml.search_problems("eng-chemical", "eng-process")        # RWCO 2020 sub-groups (eng-mechanical, eng)
cml.search_problems("tsp")                                # combinatorial TSP (tsp-core + cmenpy.tours)
cml.search_problems("quick")                              # small subset for smoke tests
mz.find_optimizers(taxonomy="swarm", primary_only=True)   # dict[str, TemplateOptimizerModel]
mz.get_optimizer("GreyWolfOptimizer")                     # single optimizer template
```

`search_problems(*groups, *, filter=None, ndim=None, names=None, exclude=None, strict_dims=True, path=None)` accepts `"math"`, `"shifted"`, `"cec"` / `"cec2005"`–`"cec2022"`, `"eng"`, `"eng-chemical"`, `"eng-process"`, `"eng-mechanical"`, `"tsp"`, and `"quick"`. Mixing incompatible domains (such as continuous `"math"` with constrained `"eng"` or combinatorial `"tsp"`) raises `ValueError`.

With `ndim=None` (default), `search_problems` returns a lazy slicable `ProblemQuery` resolved per dimension by `cml.config(..., ndim=...)`; passing an `int` or sequence of `int` resolves eagerly to `list[Problem]`. When `strict_dims=True` (default), incompatible `(problem, ndim)` pairs raise `DimensionError` (for instance `opfunu` with `ndim < 2`, `LennardJones` outside `[6, 60]`, `CEC2019` `F1`/`F2`/`F3` at `ndim=10`, or passing `ndim` to fixed-dimension `"eng"`/`"tsp"` groups); `strict_dims=False` skips incompatible functions. `path` loads `.tsp`/`.atsp` files from a directory for `"tsp"`, `exclude` drops named problems, and legacy `filter` accepts `"math"`, `"cec"`, `"eng"`, `"tsp"`, or `None`.

Optimizer discovery lives in `menzoo` (`menzoo.find_optimizers(...)`, `menzoo.get_optimizer(...)`, `menzoo.describe_optimizer(...)`).

## pandas

Every `BenchmarkResults` converts to pandas DataFrames, so you can analyze, plot or export it your own way:

```python
results = cml.create(demo_profile).execute()

results.to_dataframe()         # one row per (ndim, epoch, pop_size, problem, algorithm)
results.trials_dataframe()     # one row per trial: problem, algorithm, trial, seed, fitness, time_s, nfe
results.ranks()                # Series (single slice) or DataFrame (multi-slice) of Friedman ranks
results.ecdf()                 # empirical cumulative distribution of target hits over NFE
results.convergence()          # mean trajectory: problem, algorithm, epoch, nfe, mean_best_fitness, diversity
cml.to_dataframe(results)      # functional equivalent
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

Every exporter (`export_benchmark_to_excel`, `export_benchmark_to_csv`, `export_populations_to_hdf5`, and `export_benchmark_report`) consolidates either a single `BenchmarkResult` or a sequence of `(ndim, epoch, pop_size)` slice results into **one output per benchmark**:

- `export_benchmark_report(result, output_dir, highlight="both")` (recommended for large experiments): writes `summary.xlsx` (summary, rankings, Wilcoxon, run info, and ranking chart), `details.xlsx` (detailed metrics), and `convergence/<problem>.csv` (every epoch of every algorithm, one file per problem) directly in `output_dir`, returning `{"summary", "details", "convergence"}` paths. Per-problem convergence charts are only in the single workbook.
- `export_benchmark_to_excel(result, output_path, highlight="both", charts=...)`: writes one `.xlsx` workbook with *Summary Comparison*, *Statistical Rankings*, *Wilcoxon Analysis*, *Detailed Metrics*, *Convergence Trajectories*, *Benchmark Info*, and (for single-result runs) *Charts*. `output_path` must end in `.xlsx`; `.xls` is not supported.
- `export_benchmark_to_csv(result, output_dir)`: writes `detailed_metrics.csv`, `friedman_rankings.csv`, `wilcoxon_analysis.csv`, `trial_results.csv`, and `ecdf.csv` directly into `output_dir`.
- `export_populations_to_hdf5`: writes the population trace layout described in [HDF5 persistence and population trajectories](#hdf5-persistence-and-population-trajectories).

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


cf = cml.config(problems=cml.search_problems("quick", ndim=10), epoch=20, population=20, trials=2, metrics=FinalGap)
prof = cml.profile(algorithms={"PSO": PSO, "GWO": GWO}, config=cf, name="FinalGapDemo", seed=42)
results = cml.create(prof).execute()
stats = results.stats["Opfunu_Ackley01_10D"]["GWO"]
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


cf = cml.config(
    problems=cml.search_problems("quick", ndim=10),
    epoch=30,
    population=20,
    epoch_metrics={"fit_spread": fit_spread},
)
prof = cml.profile(algorithms={"PSO": PSO, "GWO": GWO}, config=cf, name="EpochMetricDemo", seed=42)
results = cml.create(prof).execute()
results.to_dataframe()[["fit_spread_mean", "fit_spread_final"]]
```

## Using opfunu and enoppy objects directly

`opfunu-core` and `enoppy-core` objects can go straight into `problems`; they are converted with `cml.problem(obj)` (a `cml.Problem` passes through unchanged). The category, known optimum and, for enoppy, the constraint violation are set automatically, and the known upstream enoppy defects are repaired.

```python
from enoppy.paper_based.rwco_2020 import WeldedBeamDesignProblem
from opfunu.name_based import Ackley01


cont_cf = cml.config(problems=[Ackley01(ndim=10), *cml.search_problems("quick", ndim=10)], epoch=20, population=20)
eng_cf = cml.config(problems=[WeldedBeamDesignProblem()], epoch=20, population=20)

cont_profile = cml.profile(algorithms={"PSO": PSO, "GWO": GWO}, config=cont_cf, name="Continuous")
eng_profile = cml.profile(algorithms={"PSO": PSO, "GWO": GWO}, config=eng_cf, name="Engineering")
```

Objects are recognised by their attributes (`lb`, `ub`, `evaluate`; enoppy ones also have `get_cons`). Default names are `Opfunu_<Class>_<D>D` and `Enoppy_<Class>_<D>D`; pass `cml.problem(obj, name=…)` to choose another.

## Custom algorithm

An optimizer is a `@cm.template` class with `initialize(self, ctx)` and `evolve(self, e, ctx)`; put the numeric work in `@cm.precompile` kernels inside a `@cm.module` mixin. Rules:

- Always minimise (the lab negates maximisation problems).
- `e` starts at 0 and `ctx.epochs` is the horizon.
- Use per-dimension bounds: `ctx.bounds.lows`, `ups`, `sample(ctx.rng, n)` and `clip(x)`.
- Draw random numbers from `ctx.rng` so seeds reproduce.

Pass your custom `@cm.template` directly to `cml.profile(...)`—no registration required:

```python
cf = cml.config(problems=cml.search_problems("quick", ndim=10)[:1], epoch=50, population=20, kind="continuous", trials=3)
prof = cml.profile(
    algorithms=(GaussianSearch, GWO),  # or {"GaussianSearch": GaussianSearch, "GWO": GWO}
    config=cf,
    name="WithOwn",
    seed=42,
)
```

Built-in optimizers (`PSO`, `GA`, `GWO`) live in `menzoo` and follow the same `@cm.template` contract. The full custom optimizer example is in `examples/custom_algorithm.py`.

See also [Architecture & Execution Model](architecture.md) and [Problems & Benchmark Suites](problems.md).

## Custom problem

`cml.Problem(name=…, fn=…, low=…, up=…)` takes the metadata directly: `category`, `f_global`, `x_global`, `violation` and `sense`. With `vectorized=True`, `fn` receives the whole `(pop, ndim)` block and returns `(pop,)`; see `examples/custom_problem.py` for a numba `guvectorize` objective.
