import multiprocessing as mp
import os
import sys
import threading
import warnings
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from cmenlab.benchmarking.metrics import (
    FriedmanTestResult,
    ProblemAlgorithmStats,
    WilcoxonComparison,
    apply_holm_bonferroni,
    compute_friedman_ranks,
    compute_friedman_test,
    compute_problem_stats,
    compute_wilcoxon_test,
)
from cmenlab.benchmarking.stop import Stop
from cmenlab.benchmarking.trial import EpochMetrics, TrialResult, run_trial
from cmenlab.measures.registry import MetricSet
from cmenlab.problems.base import Problem
from cmenlab.reporting.hdf5_exporter import PopulationWriter

if TYPE_CHECKING:
    import pandas as pd

ExecutionMode = Literal["auto", "single", "multithread", "multiprocess"]
EXECUTION_MODES: tuple[str, ...] = ("auto", "single", "multithread", "multiprocess")

_EPOCH_RANGE: tuple[int, int] = (1, 100_000)
_POP_RANGE: tuple[int, int] = (5, 10_000)


def _algorithm_name(algo: Any) -> str:  # noqa: ANN401  # callable / cmenpy template
    name = (
        getattr(algo, "alias", None)
        or getattr(getattr(algo, "model_class", None), "__name__", None)
        or getattr(algo, "__name__", None)
        or type(algo).__name__
    )
    if not isinstance(name, str) or not name:
        raise ValueError(f"cannot determine a non-empty name for algorithm {algo!r}")
    return name


def normalize_algorithms(algorithms: Mapping[str, Any] | Sequence[Any]) -> dict[str, Any]:
    """Validate and normalize algorithms given as a ``{name: model}`` mapping or a sequence of models."""
    if isinstance(algorithms, Mapping):
        pairs = list(algorithms.items())
    elif isinstance(algorithms, Sequence) and not isinstance(algorithms, str | bytes):
        pairs = [(_algorithm_name(algo), algo) for algo in algorithms]
    else:
        raise TypeError(
            f"algorithms must be a mapping or sequence of callables, got {type(algorithms).__name__}"
        )
    if not pairs:
        raise ValueError("algorithms must not be empty")
    normalized: dict[str, Any] = {}
    for name, algo in pairs:
        if not isinstance(name, str) or not name:
            raise ValueError(f"algorithm names must be non-empty strings, got {name!r}")
        if not callable(algo):
            raise TypeError(f"algorithm {name!r} must be callable, got {type(algo).__name__}")
        if name in normalized:
            raise ValueError(f"duplicate algorithm name {name!r}; pass a mapping to alias them")
        normalized[name] = algo
    return normalized


def _is_free_threaded() -> bool:
    fn = getattr(sys, "_is_gil_enabled", None)
    return callable(fn) and not fn()


def _resolve_mode(mode: ExecutionMode, workers: int) -> Literal["single", "multithread", "multiprocess"]:
    if workers <= 1 or mode == "single":
        return "single"
    if mode == "auto":
        return "multithread" if _is_free_threaded() else "multiprocess"
    return mode


@dataclass
class BenchmarkResult:
    """Complete results of a benchmark run including statistical tests and population dynamics.

    When the runner streams populations (``populations_path``), ``population_traces`` stays empty:
    the traces were written to that HDF5 file and dropped from memory.
    """

    stats: dict[str, dict[str, ProblemAlgorithmStats]]  # {prob_name: {algo_name: stats}}
    wilcoxon_results: dict[str, dict[str, WilcoxonComparison]]  # {prob: {algo: WilcoxonComparison}}
    friedman_ranks: dict[str, float]  # {algo_name: avg_rank}
    config: dict[str, object] = field(default_factory=dict)
    friedman_test: FriedmanTestResult | None = None
    population_traces: dict[str, dict[str, list[dict[str, object]]]] = field(default_factory=dict)

    def to_dataframe(self) -> "pd.DataFrame":
        """One row per (problem, algorithm) with every scalar metric, custom metrics and ranks."""
        from cmenlab.frames import stats_frame  # noqa: PLC0415  # frames imports this module

        return stats_frame(self)

    def trials_dataframe(self) -> "pd.DataFrame":
        """One row per independent trial (seed, fitness, time, NFE)."""
        from cmenlab.frames import trials_frame  # noqa: PLC0415  # frames imports this module

        return trials_frame(self)

    def ranks(self) -> "pd.Series[float]":
        """Friedman average ranks, best first."""
        from cmenlab.frames import ranks_series  # noqa: PLC0415  # frames imports this module

        return ranks_series(self)

    def ecdf(
        self,
        *,
        targets: Sequence[float] | np.ndarray | None = None,
        nfe_grid: Sequence[float] | np.ndarray | None = None,
        by_problem: bool = False,
    ) -> "pd.DataFrame":
        """Empirical cumulative distribution function (ECDF) of target hits over NFE."""
        from cmenlab.frames import ecdf_frame  # noqa: PLC0415  # frames imports this module

        return ecdf_frame(self, targets=targets, nfe_grid=nfe_grid, by_problem=by_problem)


@dataclass(frozen=True)
class _TaskSettings:
    """Picklable per-run settings shared by every (problem, algorithm) task."""

    epoch: int
    pop_size: int
    n_trials: int
    seed_base: int
    termination: dict[str, int | float] | None
    save_populations: bool
    population_dtype: str
    population_stride: int
    epoch_metrics: EpochMetrics | None = None
    parallel: bool | None = None


def _run_algorithm_trials(
    algorithm: Any,  # noqa: ANN401  # a cmenpy @cm.template model
    problem: Problem,
    cfg: _TaskSettings,
    trial_indices: range,
) -> list[TrialResult]:
    """Run ``trial_indices`` of one algorithm on one problem, in order (seed = seed_base + trial index)."""
    return [
        run_trial(
            algorithm,
            problem,
            cfg.epoch,
            cfg.pop_size,
            seed=cfg.seed_base + trial_idx,
            termination=cfg.termination,
            save_populations=cfg.save_populations,
            population_dtype=cfg.population_dtype,
            population_stride=cfg.population_stride,
            epoch_metrics=cfg.epoch_metrics,
            parallel=cfg.parallel,
        )
        for trial_idx in trial_indices
    ]


def _warm_up(
    algorithm: Any,  # noqa: ANN401  # a cmenpy @cm.template model
    problem: Problem,
    pop_size: int,
    epoch_metrics: EpochMetrics | None,
    *,
    parallel: bool | None = None,
) -> None:
    """Compile kernels and epoch metrics before timing and forking, without calling the real objective."""
    dummy = Problem(
        name="warm-up",
        fn=lambda block: np.sum(block**2, axis=1),
        vectorized=True,
        low=problem.low,
        up=problem.up,
    )
    run_trial(algorithm, dummy, 2, pop_size, seed=0, epoch_metrics=epoch_metrics, parallel=parallel)


_TASKS = Path("/proc/self/task")  # one entry per OS thread of this process (Linux)


def _fork_is_safe() -> bool:
    """Fork a child that exits at once, then check that the parent is left with its main thread only.

    Libraries such as OpenBLAS stop their thread pools in an at-fork handler and start them again when
    needed, so after this probe the pool forks a single-threaded process. A thread that survives the fork
    (a Python thread, numba's parallel threading layer) could hold a lock a worker needs.
    """
    if not hasattr(os, "fork") or threading.active_count() > 1 or not _TASKS.is_dir():
        return False  # no fork, a running Python thread, or no way to count OS threads (macOS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # the child only exits; it takes no lock
        pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
    return len(list(_TASKS.iterdir())) == 1


_POOL_ALGORITHMS: dict[str, Any] = {}
_POOL_PROBLEMS: list[Problem] = []
_POOL_SETTINGS: list[_TaskSettings] = []


def _exec_pool_task(task: tuple[int, str, range]) -> tuple[int, str, range, list[TrialResult]]:
    """Top-level pool worker: the ``trial_indices`` of one (problem, algorithm) pair."""
    p_idx, a_name, trial_indices = task
    prob_local, cfg = _POOL_PROBLEMS[p_idx], _POOL_SETTINGS[0]
    return (
        p_idx,
        a_name,
        trial_indices,
        _run_algorithm_trials(_POOL_ALGORITHMS[a_name], prob_local, cfg, trial_indices),
    )


class BenchmarkRunner:
    """Orchestrates internal benchmarks across algorithms and problems."""

    def __init__(  # noqa: PLR0913, PLR0917  # public run configuration; flags are keyword-only
        self,
        algorithms: Mapping[str, Any] | Sequence[Any],
        epoch: int = 500,
        pop_size: int = 50,
        n_trials: int = 10,
        n_jobs: int = 1,
        seed_base: int = 42,
        *,
        mode: ExecutionMode = "auto",
        exact_nfe: bool = True,
        save_populations: bool = False,
        population_dtype: str = "float32",
        population_stride: int = 1,
        stop: Stop | Mapping[str, object] | None = None,
        populations_path: str | Path | None = None,
        metric_set: MetricSet | None = None,
        epoch_metrics: EpochMetrics | None = None,
    ) -> None:
        if mode not in EXECUTION_MODES:
            raise ValueError(f"mode must be one of {list(EXECUTION_MODES)}, got {mode!r}")
        self.algorithms: dict[str, Any] = normalize_algorithms(algorithms)
        self.algorithm_names: list[str] = list(self.algorithms)
        self.mode: ExecutionMode = mode

        self.metric_set = metric_set
        self.epoch_metrics = epoch_metrics
        self.tol = metric_set.tol if metric_set is not None and metric_set.tol is not None else 1e-8
        self.feas_tol = (
            metric_set.feas_tol if metric_set is not None and metric_set.feas_tol is not None else 1e-6
        )
        self.epoch = epoch
        self.pop_size = pop_size
        self.n_trials = n_trials
        self.n_jobs = n_jobs
        self.seed_base = seed_base
        self.exact_nfe = exact_nfe
        self.stop = Stop.coerce(stop)
        self.populations_path = Path(populations_path) if populations_path is not None else None
        # Streaming to HDF5 needs the traces, so it implies save_populations.
        self.save_populations = save_populations or self.populations_path is not None
        self.population_dtype = population_dtype
        self.population_stride = max(1, int(population_stride))
        self._check_budget()

    def _check_budget(self) -> None:
        """Reject invalid budgets before any trial runs."""
        if not _EPOCH_RANGE[0] <= self.epoch <= _EPOCH_RANGE[1]:
            raise ValueError(f"epoch must be in [{_EPOCH_RANGE[0]}, {_EPOCH_RANGE[1]}], got {self.epoch!r}")
        if not _POP_RANGE[0] <= self.pop_size <= _POP_RANGE[1]:
            raise ValueError(f"pop_size must be in [{_POP_RANGE[0]}, {_POP_RANGE[1]}], got {self.pop_size!r}")
        # (epoch + 1) * pop_size >= 2 * 5 = 10, the smallest max_fe Stop accepts

    def _exact_budget(self) -> int:
        """The initial population plus ``epoch`` epochs of a fixed-size optimizer."""
        return (self.epoch + 1) * self.pop_size

    def _termination(self) -> dict[str, int | float] | None:
        """Effective termination dict for every trial.

        ``stop=None``: exact NFE budget ``(epoch + 1) * pop_size`` when ``exact_nfe``, else no explicit
        criteria. Explicit ``stop``: its criteria, plus that cap when ``exact_nfe`` and ``stop`` has no
        ``max_fe``. A fixed-size optimizer thus runs all ``epoch`` epochs; for the same budget across
        profiles whose ``epoch * pop_size`` match, pass ``stop=Stop(max_fe=...)``.
        """
        if self.stop is None:
            return {"max_fe": self._exact_budget()} if self.exact_nfe else None
        term = self.stop.to_termination()
        if self.exact_nfe and self.stop.max_fe is None:
            term["max_fe"] = self._exact_budget()
        return term

    def _aggregate_trials(
        self,
        prob: Problem,
        algo_name: str,
        trial_list: list[TrialResult],
    ) -> ProblemAlgorithmStats:
        """Aggregate per-trial dictionaries into a ProblemAlgorithmStats summary."""
        return compute_problem_stats(
            problem_name=prob.name,
            problem_category=prob.category,
            ndim=prob.n_dims,
            algorithm_name=algo_name,
            trials_fitness=[float(r["best_fitness"]) for r in trial_list],
            trials_time_s=[float(r["runtime_s"]) for r in trial_list],
            trials_convergence=[r["convergence"] for r in trial_list],
            trials_diversity=[r["diversity"] for r in trial_list],
            trials_exploration=[r["exploration"] for r in trial_list],
            trials_exploitation=[r["exploitation"] for r in trial_list],
            trials_stagnation=[int(r["stagnation"]) for r in trial_list],
            trials_nfe=[int(r["nfe"]) for r in trial_list],
            f_global=prob.f_global,
            x_global=prob.x_global,
            trials_nfe_trajectories=[r["nfe_trajectory"] for r in trial_list],
            trials_std_fit=[r["std_fit_trajectory"] for r in trial_list],
            trials_solutions=[sol for r in trial_list if (sol := r["best_solution"]) is not None],
            trials_cv=[float(r["constraint_violation"]) for r in trial_list],
            trials_stop_reason=[str(r["stop_reason"]) for r in trial_list],
            trials_epoch_series=[r["epoch_series"] for r in trial_list],
            trials_init_best=[float(r.get("init_best", float("nan"))) for r in trial_list],
            trials_init_nfe=[float(r.get("init_nfe", float("nan"))) for r in trial_list],
            tol=self.tol,
            metric_set=self.metric_set,
            maximize=prob.sense == "max",
        )

    def _execute(  # noqa: PLR0913  # private helper; all arguments are required
        self,
        problems: list[Problem],
        cfg: _TaskSettings,
        *,
        workers: int,
        mode: Literal["single", "multithread", "multiprocess"],
        verbose: bool,
        writer: PopulationWriter | None,
    ) -> dict[tuple[int, str], list[TrialResult]]:
        """Run every (problem, algorithm) task, sequentially or on a pool; keyed by (problem index, algo).

        Each finished task is handed to ``writer`` (parent process only) and its traces are then dropped.
        """
        keys = [(p_idx, a_name) for p_idx in range(len(problems)) for a_name in self.algorithm_names]
        total = len(keys)
        results: dict[tuple[int, str], list[TrialResult]] = {}

        def deliver(p_idx: int, a_name: str, trials: list[TrialResult]) -> None:
            if writer is not None:
                writer.write_block(problems[p_idx], a_name, [t["population_trace"] for t in trials])
                for t in trials:
                    t["population_trace"] = None
            results[(p_idx, a_name)] = trials

        pool_size = min(workers, total * self.n_trials)
        if mode == "multiprocess" and pool_size > 1 and not _fork_is_safe():
            warnings.warn(
                "cmenlab: running sequentially; the process pool needs fork, and this process either has no "
                "fork (Windows) or keeps threads across a fork (a Python thread, numba's parallel threading "
                "layer), which could deadlock the workers",
                RuntimeWarning,
                stacklevel=3,
            )
            pool_size = 1
        if pool_size > 1 and mode == "multithread":
            self._execute_threads(problems, keys, cfg, pool_size=pool_size, verbose=verbose, deliver=deliver)
            return results
        if pool_size > 1 and mode == "multiprocess":
            self._execute_pool(problems, keys, cfg, pool_size=pool_size, verbose=verbose, deliver=deliver)
            return results

        for task_idx, (p_idx, a_name) in enumerate(keys, start=1):
            prob = problems[p_idx]
            if verbose:
                print(
                    f"[{task_idx}/{total}] Running {a_name} on {prob.name} ({self.n_trials} trials)...",
                    flush=True,
                )
            deliver(
                p_idx,
                a_name,
                _run_algorithm_trials(self.algorithms[a_name], prob, cfg, range(cfg.n_trials)),
            )
        return results

    def _drain_futures(
        self,
        futures: list[Future[tuple[int, str, range, list[TrialResult]]]],
        problems: list[Problem],
        keys: list[tuple[int, str]],
        *,
        verbose: bool,
        deliver: Callable[[int, str, list[TrialResult]], None],
    ) -> None:
        """Collect per-trial futures and call ``deliver`` once per ``(problem, algorithm)`` in order."""
        total = len(keys)
        done: dict[tuple[int, str], dict[int, TrialResult]] = {key: {} for key in keys}
        finished = 0
        for fut in as_completed(futures):
            p_idx, a_name, indices, trials = fut.result()
            part = done[(p_idx, a_name)]
            part.update(zip(indices, trials, strict=True))
            if len(part) < self.n_trials:
                continue
            finished += 1
            if verbose:
                print(f"[{finished}/{total}] Done {a_name} on {problems[p_idx].name}", flush=True)
            deliver(p_idx, a_name, [part[i] for i in range(self.n_trials)])

    def _execute_threads(  # noqa: PLR0913  # private helper; all arguments are required
        self,
        problems: list[Problem],
        keys: list[tuple[int, str]],
        cfg: _TaskSettings,
        *,
        pool_size: int,
        verbose: bool,
        deliver: Callable[[int, str, list[TrialResult]], None],
    ) -> None:
        """Run ``keys`` on a thread pool, one task per trial."""

        def _task(p_idx: int, a_name: str, chunk: range) -> tuple[int, str, range, list[TrialResult]]:
            return (
                p_idx,
                a_name,
                chunk,
                _run_algorithm_trials(self.algorithms[a_name], problems[p_idx], cfg, chunk),
            )

        if verbose:
            print(
                f"Running pool ({pool_size} threads) over {len(problems)} problem(s) x "
                f"{len(self.algorithm_names)} algorithm(s), {self.n_trials} trial(s) each...",
                flush=True,
            )
        pool = ThreadPoolExecutor(max_workers=pool_size)
        try:
            futures = [
                pool.submit(_task, p_idx, a_name, range(i, i + 1))
                for p_idx, a_name in keys
                for i in range(self.n_trials)
            ]
            self._drain_futures(futures, problems, keys, verbose=verbose, deliver=deliver)
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        pool.shutdown(wait=True)

    def _execute_pool(  # noqa: PLR0913  # private helper; all arguments are required
        self,
        problems: list[Problem],
        keys: list[tuple[int, str]],
        cfg: _TaskSettings,
        *,
        pool_size: int,
        verbose: bool,
        deliver: Callable[[int, str, list[TrialResult]], None],
    ) -> None:
        """Run ``keys`` on a fork process pool, one task per trial.

        ``deliver`` is called once per (problem, algorithm) pair, with its trials in order.
        """
        # fork workers inherit these module globals, so algorithms, problems and settings are never pickled
        global _POOL_ALGORITHMS, _POOL_PROBLEMS, _POOL_SETTINGS  # noqa: PLW0603
        _POOL_ALGORITHMS, _POOL_PROBLEMS, _POOL_SETTINGS = self.algorithms, problems, [cfg]
        try:
            if verbose:
                print(
                    f"Running pool ({pool_size} processes) over {len(problems)} problem(s) x "
                    f"{len(self.algorithm_names)} algorithm(s), {self.n_trials} trial(s) each...",
                    flush=True,
                )
            pool = ProcessPoolExecutor(max_workers=pool_size, mp_context=mp.get_context("fork"))
            try:
                futures = [
                    pool.submit(_exec_pool_task, (p_idx, a_name, range(i, i + 1)))
                    for p_idx, a_name in keys
                    for i in range(self.n_trials)
                ]
                self._drain_futures(futures, problems, keys, verbose=verbose, deliver=deliver)
            except BaseException:
                # A failed task or Ctrl+C must not wait for the rest of the queue: drop it, stop the workers
                # still running (no stray processes; no pool thread left in this process), and re-raise.
                for worker in list((pool._processes or {}).values()):  # noqa: SLF001  # terminate_workers: 3.14+
                    worker.terminate()
                pool.shutdown(wait=True, cancel_futures=True)  # joins the pool threads
                raise
            pool.shutdown(wait=True)
        finally:
            _POOL_ALGORITHMS = {}
            _POOL_PROBLEMS = []
            _POOL_SETTINGS = []

    def _aggregate_all(
        self,
        problems: list[Problem],
        trials: dict[tuple[int, str], list[TrialResult]],
    ) -> tuple[dict[str, dict[str, ProblemAlgorithmStats]], dict[str, dict[str, list[dict[str, object]]]]]:
        """Summarise per-trial results into per-problem stats and in-memory population traces."""
        keep_traces = self.save_populations and self.populations_path is None
        all_stats: dict[str, dict[str, ProblemAlgorithmStats]] = {}
        population_traces: dict[str, dict[str, list[dict[str, object]]]] = {}
        for p_idx, prob in enumerate(problems):
            prob_name = prob.name
            all_stats[prob_name] = {}
            if keep_traces:
                population_traces[prob_name] = {}
            for algo_name in self.algorithm_names:
                trial_list = trials[(p_idx, algo_name)]
                all_stats[prob_name][algo_name] = self._aggregate_trials(prob, algo_name, trial_list)
                if keep_traces:
                    population_traces[prob_name][algo_name] = [
                        trace for trace in (r["population_trace"] for r in trial_list) if trace is not None
                    ]
        return all_stats, population_traces

    @staticmethod
    def _pairwise_wilcoxon(
        all_stats: dict[str, dict[str, ProblemAlgorithmStats]],
        ref_algo: str,
    ) -> dict[str, dict[str, WilcoxonComparison]]:
        """Wilcoxon rank-sum comparison of every algorithm against ``ref_algo`` on each problem."""
        wilcoxon_results: dict[str, dict[str, WilcoxonComparison]] = {}
        for prob_name, algo_dict in all_stats.items():
            wilcoxon_results[prob_name] = {}
            if ref_algo and ref_algo in algo_dict:
                ref_fits = algo_dict[ref_algo].trials_fitness
                for algo_name, stats in algo_dict.items():
                    if algo_name == ref_algo:
                        wilcoxon_results[prob_name][algo_name] = WilcoxonComparison(
                            problem_name=prob_name,
                            target_algorithm=ref_algo,
                            baseline_algorithm=ref_algo,
                            target_mean=stats.mean,
                            baseline_mean=stats.mean,
                            sign="=",
                        )
                    else:
                        comp = compute_wilcoxon_test(
                            ref_fits,
                            stats.trials_fitness,
                            problem_name=prob_name,
                            target_name=ref_algo,
                            baseline_name=algo_name,
                            maximize=stats.maximize,
                        )
                        wilcoxon_results[prob_name][algo_name] = comp
        return wilcoxon_results

    def run(
        self,
        problems: list[Problem],
        *,
        verbose: bool = True,
        suite: str = "Custom",
    ) -> BenchmarkResult:
        """Run benchmark suite on given problems. An empty ``problems`` list returns an empty result.

        Raises ``ValueError`` before any trial when the budget is invalid or two problems share a name.
        """
        self._check_budget()
        names = [p.name for p in problems]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"problem names must be unique, duplicated: {duplicates}")
        termination = self._termination()
        workers = (os.cpu_count() or 1) if self.n_jobs == -1 else max(1, int(self.n_jobs))
        effective_mode = _resolve_mode(self.mode, workers)
        cmenpy_parallel: bool | None = False if effective_mode != "single" else None
        cfg = _TaskSettings(
            epoch=self.epoch,
            pop_size=self.pop_size,
            n_trials=self.n_trials,
            seed_base=self.seed_base,
            termination=termination,
            save_populations=self.save_populations,
            population_dtype=self.population_dtype,
            population_stride=self.population_stride,
            epoch_metrics=self.epoch_metrics,
            parallel=cmenpy_parallel,
        )
        ref_algo = (self.metric_set.ref_algo or None) if self.metric_set is not None else None
        ref_algo = ref_algo or (self.algorithm_names[0] if self.algorithm_names else "")
        config = {
            "epoch": self.epoch,
            "pop_size": self.pop_size,
            "n_trials": self.n_trials,
            "seed_base": self.seed_base,
            "algorithms": self.algorithm_names,
            "ref_algo": ref_algo,
            "n_problems": len(problems),
            "suite": suite,
            "exact_nfe": self.exact_nfe,
            "stop": dict(termination) if termination is not None else {},
            "tol": self.tol,
            "feas_tol": self.feas_tol,
            "mode": effective_mode,
        }

        if problems:
            for algo_name in self.algorithm_names:
                _warm_up(
                    self.algorithms[algo_name],
                    problems[0],
                    self.pop_size,
                    self.epoch_metrics,
                    parallel=cmenpy_parallel,
                )

        writer = (
            PopulationWriter(self.populations_path, config) if self.populations_path is not None else None
        )
        try:
            trials = self._execute(
                problems, cfg, workers=workers, mode=effective_mode, verbose=verbose, writer=writer
            )
        except BaseException:
            if writer is not None:
                writer.discard()
            raise
        if writer is not None:
            writer.close()

        all_stats, population_traces = self._aggregate_all(problems, trials)

        # Statistical analysis (Wilcoxon rank-sum test against the reference algorithm)
        wilcoxon_results = self._pairwise_wilcoxon(all_stats, ref_algo)
        apply_holm_bonferroni(wilcoxon_results, stats=all_stats)
        friedman_ranks = compute_friedman_ranks(all_stats)
        friedman_test = compute_friedman_test(all_stats)

        return BenchmarkResult(
            stats=all_stats,
            wilcoxon_results=wilcoxon_results,
            friedman_ranks=friedman_ranks,
            config=config,
            friedman_test=friedman_test,
            population_traces=population_traces,
        )
