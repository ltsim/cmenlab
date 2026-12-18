# Architecture & Execution Model

`cmenlab` separates problem definitions (`problems/`), trial execution (`benchmarking/`), metric aggregation and statistical tests (`measures/`), and DataFrame or file reporting (`frames.py`, `reporting/`).

## End-to-end pipeline

1. **Declaration (`declarative.py`, `search.py`)**: Decorating a class with `@cml.benchmark(kind=..., ndim=..., seed=..., strict_dims=True)` checks algorithm names against `ALGORITHM_REGISTRY` and validates `BenchmarkKind` (`"continuous"`, `"constrained"`, `"combinatorial"`, `"discrete"`, or `"mixed"`). Lazy `ProblemQuery` objects are materialized per dimension, raw `opfunu`, `enoppy`, or `tsplib` instances are wrapped via `cml.problem(...)`, and any incompatible `(problem, ndim)` pair raises `DimensionError` when `strict_dims=True`.
2. **Slice expansion (`cml.run`)**: Paired `(epoch, pop_size)` profiles crossed with `ndim` produce one `BenchmarkResult` per `(ndim, epoch, pop_size)` slice. Each result records `config["kind"]`, `config["seed_base"]`, and `config["ndim"]` when applicable.
3. **Trial execution (`benchmarking/runner.py`, `trial.py`, `evaluator.py`)**: Every `(problem, algorithm, trial_idx)` cell runs inside `cmenpy.solve()` with a `cm.Tracker` and a `BudgetedEvaluator` (passing `problem.space`, such as `cmenpy.tours`, for combinatorial `tsp-core` problems). The evaluator tracks `n_evals`, enforces `max_fe`, negates objectives when `sense == "max"`, and maps `NaN` fitness values to `+inf`. Each epoch records `global_best_fit`, `nfe_trajectory`, spatial diversity (`mean(|median(X_t) - X_t|)`), population fitness spread, and any custom `epoch_metrics`.
4. **Metric aggregation (`measures/`)**: Each `(problem, algorithm)` cell's `TrialRecord` list is summarized by `DEFAULT_METRICS` or a custom `@cml.metrics` `MetricSet`.
5. **Statistical inference (`measures/inference.py`, `benchmarking/metrics.py`)**: Pairwise Mann-Whitney $U$ (Wilcoxon rank-sum) tests with Holm-Bonferroni correction (grouped by dimension) and Friedman omnibus + Derrac post-hoc tests are computed against `ref_algo`.
6. **Views and export (`frames.py`, `reporting/`)**: Results convert to pandas DataFrames or write out as one consolidated `.xlsx` workbook, flat CSV directory, `.h5` trace archive, or split report directory per benchmark.

## Budget and evaluation accounting

Every trial initializes one population (`pop_size` evaluations) and runs up to `epoch` optimization iterations. When `Stop` leaves `max_fe` unset, `cml.run()` sets `max_fe = (epoch + 1) * pop_size` so the initial population plus `epoch` full epochs fit inside the cap. When comparing different `(epoch, pop_size)` profiles under the exact same evaluation budget (such as the CEC `MaxFES` convention), pass `stop=cml.Stop(max_fe=50_000)`.

The first satisfied stopping rule (`fe`, `epoch`, `time`, or `early_stop`) ends the trial, stores `stop_reason` on the trial, and aggregates counts per cell in `Stop_Reasons` (for example, `fe:30`).

## Parallelism and reproducibility

By default (`n_jobs=-1`), `BenchmarkRunner` spreads every `(problem, algorithm, trial_idx)` task across all CPU cores using POSIX `fork` worker processes, sharing read-only problem definitions without pickling overhead. On platforms without `fork` (such as Windows) or when `n_jobs=1`, execution falls back to a sequential loop.

Trial `i` (0-indexed) receives seed `seed_base + i` (default `seed_base=42`), passed into `cmenpy` so results stay deterministic regardless of worker scheduling order. For large runs, passing `populations="path/to/populations.h5"` streams population matrices to disk via `PopulationWriter` as each `(problem, algorithm)` block finishes, keeping `BenchmarkResult.population_traces` empty in memory.
