# Architecture & Execution Model

`cmenlab` separates **problem definition** (`problems/`), **optimizer execution** (`benchmarking/`), **metric evaluation & inference** (`measures/`), and **reporting** (`frames.py`, `reporting/`).

## End-to-End Pipeline

1. **Declaration (`declarative.py`, `search.py`)**: `@cml.benchmark(kind=..., ndim=..., seed=..., strict_dims=True)` validates algorithm names against `ALGORITHM_REGISTRY`, validates `BenchmarkKind` (`"continuous"`, `"constrained"`, `"combinatorial"`, `"discrete"`, `"mixed"`), resolves lazy `ProblemQuery` objects (or coerces `opfunu`/`enoppy`/`tsplib` objects via `cml.problem(...)`), and raises `DimensionError` on incompatible `(problem, ndim)` combinations when `strict_dims=True`.
2. **Slice Expansion (`cml.run`)**: Paired `(epoch, pop_size)` profiles crossed with `ndim` slices produce one `BenchmarkResult` per `(ndim, epoch, pop_size)` slice (each carrying `config["kind"]`, `config["seed_base"]`, and `config["ndim"]` when applicable).
3. **Trial Execution (`benchmarking/runner.py`, `trial.py`, `evaluator.py`)**:
   - Each `(problem, algorithm, trial_idx)` cell runs inside `cmenpy.solve()` with a `cm.Tracker` and a `BudgetedEvaluator` (using `problem.space` decoders such as `cmenpy.tours` for combinatorial `tsp-core` problems).
   - The evaluator counts actual objective calls (`n_evals`), enforces exact `max_fe` caps, negates objectives when `sense == "max"`, and maps `NaN` fitness values to `+inf`.
   - Per-epoch snapshots capture `global_best_fit`, `nfe_trajectory`, spatial diversity (`mean(|median(X_t) - X_t|)`), population fitness spread, and optional custom `epoch_metrics`.
4. **Metric Aggregation (`measures/`)**: Each `(problem, algorithm)` cell's list of `TrialRecord` objects is evaluated by `DEFAULT_METRICS` (or a custom `@cml.metrics` `MetricSet`).
5. **Statistical Inference (`measures/inference.py`, `benchmarking/metrics.py`)**: Mann-Whitney $U$ (Wilcoxon rank-sum) with Holm-Bonferroni correction (grouped by dimension) and Friedman omnibus + Derrac post-hoc tests are computed against `ref_algo`.
6. **Views & Export (`frames.py`, `reporting/`)**: Results convert directly to pandas DataFrames or consolidate per benchmark into a single `.xlsx` workbook, one flat CSV directory, one `.h5` file, or one split report directory.

## Budget & Evaluation Accounting

Every trial initializes one population (`pop_size` evaluations) and then runs up to `epoch` optimization iterations:

- **Default FE cap**: When `Stop` does not set `max_fe`, `cml.run()` assigns `max_fe = (epoch + 1) * pop_size` (initial population plus `epoch` full epochs).
- **Exact shared budget (CEC `MaxFES`)**: Pass `stop=cml.Stop(max_fe=50_000)` when comparing different `(epoch, pop_size)` profiles under the exact same evaluation budget.
- **Stop reasons**: The first satisfied criterion (`fe`, `epoch`, `time`, or `early_stop`) terminates the trial and is recorded per trial (`stop_reason`) and aggregated per cell (`Stop_Reasons`, e.g. `fe:30`).

## Parallelism & Reproducibility

- **Process pool (`n_jobs`)**: `n_jobs=-1` (default) uses all CPU cores via POSIX `fork` worker processes, sharing read-only problem definitions without pickling overhead. On platforms without `fork` (e.g. Windows) or when `n_jobs=1`, execution falls back to a sequential loop.
- **Deterministic seeding**: Trial `i` (0-indexed) receives seed `seed_base + i` (default `seed_base=42`), passed into `cmenpy` so every `(problem, algorithm, trial_idx)` is reproducible independently of worker scheduling order.
- **Streaming HDF5 traces**: Passing `populations="path/to/populations.h5"` writes population positions on disk as each `(problem, algorithm)` block finishes via `PopulationWriter`, keeping memory usage bounded (`BenchmarkResult.population_traces` remains empty).
