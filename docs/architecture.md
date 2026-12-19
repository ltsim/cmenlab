# Architecture & Execution Model

`cmenlab` separates problem definitions (`problems/`), trial execution (`benchmarking/`), metric aggregation and statistical tests (`measures/`), and DataFrame or file reporting (`frames.py`, `reporting/`).

## End-to-end pipeline

1. **4-layer declarative setup (`declarative.py`, `search.py`)**:
   - `cml.config(problems=..., epoch=..., population=..., ndim=..., kind=..., trials=..., stop=..., metrics=..., epoch_metrics=..., exact_nfe=True, strict_dims=True)` validates and freezes the experimental protocol and domain into a `BenchmarkConfig`. Lazy `ProblemQuery` objects are materialized per dimension, raw `opfunu`, `enoppy`, or `tsplib` instances are wrapped via `cml.problem(...)`, and incompatible `(problem, ndim)` pairs raise `DimensionError` when `strict_dims=True`.
   - `cml.profile(algorithms=..., config=..., name=..., seed=...)` binds optimizer templates (from `menzoo.get_optimizer(...)` or custom `@cm.template` classes), name, and seed to a reusable `BenchmarkConfig`, returning a `BenchmarkProfile`.
   - `cml.create(bench_profile, save_populations=False, population_dtype="float32", population_stride=1)` validates executor settings and population recording policy, returning an immutable `Benchmark`.
   - `benchmark.execute(njobs=-1, mode="auto", path=None, verbose=False)` controls runtime parallelism and optional HDF5 persistence.
2. **Slice expansion (`benchmark.execute`)**: Paired `(epoch, population)` profiles crossed with `ndim` produce one `BenchmarkResult` per `(ndim, epoch, population)` slice, wrapped in a `BenchmarkResults` sequence. Each result records `config["kind"]`, `config["seed_base"]`, and `config["ndim"]` when applicable.
3. **Trial execution (`benchmarking/runner.py`, `trial.py`, `evaluator.py`)**: Every `(problem, algorithm, trial_idx)` cell runs inside `cmenpy.solve()` with a `cm.Tracker` and a `BudgetedEvaluator` (passing `problem.space`, such as `cmenpy.tours`, for combinatorial `tsp-core` problems). The evaluator tracks `n_evals`, enforces `max_fe`, negates objectives when `sense == "max"`, and maps `NaN` fitness values to `+inf`. Each epoch records `global_best_fit`, `nfe_trajectory`, spatial diversity (`mean(|median(X_t) - X_t|)`), population fitness spread, and any custom `epoch_metrics`.
4. **Metric aggregation (`measures/`)**: Each `(problem, algorithm)` cell's `TrialRecord` list is summarized by `DEFAULT_METRICS` or a custom `@cml.metrics` `MetricSet`.
5. **Statistical inference (`measures/inference.py`, `benchmarking/metrics.py`)**: Pairwise Mann-Whitney $U$ (Wilcoxon rank-sum) tests with Holm-Bonferroni correction (grouped by dimension) and Friedman omnibus + Derrac post-hoc tests are computed against `ref_algo`.
6. **Persistence, views, and export (`frames.py`, `reporting/`)**: Passing `path="results/exp.h5"` to `execute()` persists the full `BenchmarkResults` to HDF5 (reloadable via `cml.load_benchmark_from_hdf5`). Results convert to pandas DataFrames or write out as `.xlsx`, CSV directories, `.h5` archives, or split reports.

## Budget and evaluation accounting

Every trial initializes one population (`population` evaluations) and runs up to `epoch` optimization iterations. When `Stop` leaves `max_fe` unset, `BenchmarkRunner` sets `max_fe = (epoch + 1) * population` so the initial population plus `epoch` full epochs fit inside the cap. When comparing different `(epoch, population)` profiles under the exact same evaluation budget (such as the CEC `MaxFES` convention), pass `stop=cml.Stop(max_fe=50_000)` to `cml.config()`.

The first satisfied stopping rule (`fe`, `epoch`, `time`, or `early_stop`) ends the trial, stores `stop_reason` on the trial, and aggregates counts per cell in `Stop_Reasons` (for example, `fe:30`).

## Parallelism and reproducibility

`benchmark.execute(njobs=-1, mode="auto")` selects `"multithread"` on free-threaded Python and `"multiprocess"` on GIL Python (`mode` accepts `"auto" | "single" | "multithread" | "multiprocess"`). In `"multithread"` and `"multiprocess"` modes, `cmenpy` `parallel=False` is set automatically to avoid nested oversubscription.

Trial `i` (0-indexed) receives seed `seed + i` (default `seed=42` in `cml.profile()`), passed into `cmenpy` so results stay deterministic regardless of worker scheduling order. `save_populations=False` by default; pass `save_populations=True` to `cml.create()` along with `path="results/exp.h5"` on `execute()` to store full population traces in HDF5 and clear them from memory.
