"""Declarative benchmark API: ``config()`` -> ``profile()`` -> ``create()`` -> ``execute()``.

Examples::

    import cmenlab as cml

    cf = cml.config(
        epoch=(20, 50),
        population=(50, 20),
        ndim=(2, 5, 10),
        problems=cml.search_problems("math", "cec2019"),
        kind="continuous",
        trials=2,
    )
    prof = cml.profile(algorithms={"PSO": PSO, "GWO": GWO}, config=cf, name="MathBenchmark", seed=42)
    bench = cml.create(prof)
    results = bench.execute(njobs=-1, path="results/math.h5")
    df = results.to_dataframe()
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, overload

from cmenlab.benchmarking.runner import (
    BenchmarkResult,
    BenchmarkRunner,
    ExecutionMode,
    normalize_algorithms,
)
from cmenlab.benchmarking.stop import Stop
from cmenlab.measures.registry import MetricSet
from cmenlab.measures.registry import metrics as metrics_decorator
from cmenlab.problems.adapt import problem
from cmenlab.problems.base import BENCHMARK_KINDS, BenchmarkKind, DimensionError, Problem, infer_problem_kind
from cmenlab.search import ProblemQuery

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

    from cmenlab.benchmarking.metrics import FriedmanTestResult, ProblemAlgorithmStats, WilcoxonComparison
    from cmenlab.benchmarking.trial import EpochMetrics


@dataclass(frozen=True)
class BenchmarkResults(Sequence[BenchmarkResult]):
    """Immutable sequence of one or more ``BenchmarkResult`` profiles with unified views and exports."""

    profiles: tuple[BenchmarkResult, ...]
    path: Path | None = None

    def __len__(self) -> int:  # ty: ignore[missing-override-decorator]
        return len(self.profiles)

    def __iter__(self) -> Iterator[BenchmarkResult]:  # ty: ignore[missing-override-decorator]
        return iter(self.profiles)

    @overload
    def __getitem__(self, index: int) -> BenchmarkResult: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[BenchmarkResult, ...]: ...
    def __getitem__(  # ty: ignore[missing-override-decorator]
        self, index: int | slice
    ) -> BenchmarkResult | tuple[BenchmarkResult, ...]:
        return self.profiles[index]

    def _single(self) -> BenchmarkResult:
        if len(self.profiles) != 1:
            raise ValueError("Multiple profiles present; index results[i] or use .to_dataframe()")
        return self.profiles[0]

    @property
    def stats(self) -> dict[str, dict[str, ProblemAlgorithmStats]]:
        return self._single().stats

    @property
    def wilcoxon_results(self) -> dict[str, dict[str, WilcoxonComparison]]:
        return self._single().wilcoxon_results

    @property
    def friedman_ranks(self) -> dict[str, float]:
        return self._single().friedman_ranks

    @property
    def friedman_test(self) -> FriedmanTestResult | None:
        return self._single().friedman_test

    @property
    def config(self) -> dict[str, object]:
        return self._single().config

    @property
    def population_traces(self) -> dict[str, dict[str, list[dict[str, object]]]]:
        return self._single().population_traces

    def to_dataframe(self) -> pd.DataFrame:
        from cmenlab.frames import to_dataframe  # noqa: PLC0415

        return to_dataframe(self.profiles)

    def trials_dataframe(self) -> pd.DataFrame:
        from cmenlab.frames import trials_frame  # noqa: PLC0415

        return trials_frame(self.profiles)

    def convergence(self) -> pd.DataFrame:
        from cmenlab.frames import convergence_frame  # noqa: PLC0415

        return convergence_frame(self.profiles)

    def ecdf(
        self,
        *,
        targets: Sequence[float] | np.ndarray | None = None,
        nfe_grid: Sequence[float] | np.ndarray | None = None,
        by_problem: bool = False,
    ) -> pd.DataFrame:
        from cmenlab.frames import ecdf_frame  # noqa: PLC0415

        return ecdf_frame(self.profiles, targets=targets, nfe_grid=nfe_grid, by_problem=by_problem)

    def ranks(self) -> pd.Series[float] | pd.DataFrame:
        import pandas as pd  # noqa: PLC0415

        from cmenlab.frames import ranks_series  # noqa: PLC0415
        from cmenlab.reporting._profiles import labelled  # noqa: PLC0415

        if len(self.profiles) == 1:
            return ranks_series(self.profiles[0])
        return pd.DataFrame(
            {
                label: pd.Series(res.friedman_ranks, dtype=float)
                for label, res in labelled(list(self.profiles))
            }
        )

    def to_excel(self, output_path: str | Path, **kwargs: Any) -> Path:  # noqa: ANN401
        from cmenlab.reporting.excel_exporter import export_benchmark_to_excel  # noqa: PLC0415

        return export_benchmark_to_excel(self.profiles, output_path, **kwargs)

    def to_report(self, output_dir: str | Path, **kwargs: Any) -> dict[str, Path]:  # noqa: ANN401
        from cmenlab.reporting.excel_exporter import export_benchmark_report  # noqa: PLC0415

        return export_benchmark_report(self.profiles, output_dir, **kwargs)

    def to_csv(self, output_dir: str | Path = "benchmark_csv") -> dict[str, Path]:
        from cmenlab.reporting.csv_exporter import export_benchmark_to_csv  # noqa: PLC0415

        return export_benchmark_to_csv(self.profiles, output_dir)

    def to_hdf5(
        self,
        output_path: str | Path,
        *,
        include_populations: bool = False,
        compression: str = "lzf",
    ) -> Path:
        from cmenlab.reporting.hdf5_exporter import export_benchmark_to_hdf5  # noqa: PLC0415

        return export_benchmark_to_hdf5(
            self.profiles,
            output_path,
            include_populations=include_populations,
            compression=compression,
        )


@dataclass(frozen=True)
class BenchmarkConfig:
    """Validated immutable experimental protocol (problems, budgets, stopping rules, and metrics)."""

    problems: tuple[Problem, ...]
    kind: BenchmarkKind
    profiles: tuple[tuple[int, int], ...]
    trials: int = 10
    ndims: tuple[int, ...] | None = None
    problems_by_dim: tuple[tuple[int | None, tuple[Problem, ...]], ...] = ()
    multi_dim: bool = False
    stop: Stop | None = None
    metric_set: MetricSet | None = None
    epoch_metrics: EpochMetrics | None = None
    exact_nfe: bool = True


@dataclass(frozen=True)
class BenchmarkProfile:
    """Validated immutable association of algorithms, name, and seed with a ``BenchmarkConfig``."""

    name: str
    algorithms: tuple[tuple[str, Any], ...]
    config: BenchmarkConfig
    seed: int = 42


def _is_seq(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, str | bytes)


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _check_ndims(ndim: int | Sequence[int] | None) -> tuple[tuple[int, ...] | None, bool]:
    if ndim is None:
        return None, False
    if isinstance(ndim, bool):
        raise DimensionError(f"ndim must be a positive int or sequence of ints, got {ndim!r}")
    if isinstance(ndim, int):
        if ndim <= 0:
            raise DimensionError(f"ndim must be a positive int, got {ndim!r}")
        return (ndim,), False
    if not _is_seq(ndim):
        raise DimensionError(f"ndim must be an int or sequence of ints, got {type(ndim).__name__}")
    if not ndim:
        raise DimensionError("ndim sequence must not be empty")
    dims: list[int] = []
    for d in ndim:
        if isinstance(d, bool) or not isinstance(d, int) or d <= 0:
            raise DimensionError(f"ndim entries must be positive ints, got {d!r}")
        dims.append(d)
    if len(set(dims)) != len(dims):
        dups = sorted({d for d in dims if dims.count(d) > 1})
        raise DimensionError(f"duplicate ndim values {dups}; each dimension may appear once")
    return tuple(dims), True


def _check_seed(seed: object) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {seed!r}")
    return seed


def _check_kind(kind: object) -> BenchmarkKind | None:
    if kind is None:
        return None
    if kind not in BENCHMARK_KINDS:
        raise ValueError(f"Unknown benchmark kind {kind!r}. Choose from {list(BENCHMARK_KINDS)}.")
    return cast("BenchmarkKind", kind)


def _validate_problems_kind(
    name: str,
    problems: tuple[Problem, ...],
    declared_kind: BenchmarkKind | None,
) -> BenchmarkKind:
    inferred = {infer_problem_kind(p) for p in problems}
    if declared_kind is not None:
        mismatched = [p.name for p in problems if infer_problem_kind(p) != declared_kind]
        if mismatched:
            raise ValueError(
                f"{name}: benchmark declared kind={declared_kind!r}, but problems {mismatched[:5]} "
                f"have incompatible kind(s) {sorted(inferred - {declared_kind})}"
            )
        return declared_kind
    if len(inferred) > 1:
        raise ValueError(
            f"{name}: cannot mix different benchmark kinds {sorted(inferred)} in one BenchmarkConfig. "
            "Separate continuous, constrained, and combinatorial problems into distinct benchmarks."
        )
    return next(iter(inferred))


def _resolve_query_problems(
    name: str,
    query: ProblemQuery,
    ndims: tuple[int, ...] | None,
    declared_kind: BenchmarkKind | None,
    *,
    strict_dims: bool,
) -> tuple[BenchmarkKind, tuple[tuple[int | None, tuple[Problem, ...]], ...]]:
    if declared_kind is not None and query.kind is not None and query.kind != declared_kind:
        raise ValueError(
            f"{name}: benchmark declared kind={declared_kind!r}, but problems query has kind={query.kind!r}"
        )
    effective_kind = declared_kind or query.kind
    if ndims is not None and effective_kind is not None and effective_kind != "continuous":
        raise DimensionError(
            f"{name}: kind={effective_kind!r} benchmarks have fixed dimensions and do not accept ndim={ndims}"
        )
    if ndims is None:
        resolved = tuple(query.resolve(None, strict_dims=strict_dims))
        if not resolved:
            raise ValueError(f"{name}.problems is empty; provide at least one Problem")
        return _validate_problems_kind(name, resolved, declared_kind), ((None, resolved),)
    by_dim: list[tuple[int | None, tuple[Problem, ...]]] = []
    final_kind_opt: BenchmarkKind | None = declared_kind
    for d in ndims:
        resolved = tuple(query.resolve(d, strict_dims=strict_dims))
        if not resolved:
            raise DimensionError(f"{name}: no problems available for ndim={d}")
        final_kind_opt = _validate_problems_kind(name, resolved, final_kind_opt)
        by_dim.append((d, resolved))
    return cast("BenchmarkKind", final_kind_opt), tuple(by_dim)


def _resolve_problems(
    name: str,
    raw_problems: object,
    ndims: tuple[int, ...] | None,
    declared_kind: BenchmarkKind | None,
    *,
    strict_dims: bool,
) -> tuple[BenchmarkKind, tuple[tuple[int | None, tuple[Problem, ...]], ...]]:
    if isinstance(raw_problems, ProblemQuery):
        return _resolve_query_problems(name, raw_problems, ndims, declared_kind, strict_dims=strict_dims)

    if not _is_seq(raw_problems):
        raise TypeError(
            f"{name}.problems must be a ProblemQuery or sequence of Problem, "
            f"got {type(raw_problems).__name__}"
        )
    raw_seq = cast("Sequence[object]", raw_problems)
    if not raw_seq:
        raise ValueError(f"{name}.problems is empty; provide at least one Problem")
    try:
        converted = tuple(problem(p) for p in raw_seq)
    except TypeError as exc:
        raise TypeError(
            f"{name}.problems must contain Problem or opfunu/enoppy/tsplib objects: {exc}"
        ) from exc

    final_kind = _validate_problems_kind(name, converted, declared_kind)
    if ndims is None:
        return final_kind, ((None, converted),)
    if final_kind != "continuous":
        raise DimensionError(
            f"{name}: kind={final_kind!r} benchmarks have fixed dimensions and do not accept ndim={ndims}"
        )
    by_dim_eager: list[tuple[int | None, tuple[Problem, ...]]] = []
    for d in ndims:
        matching = tuple(p for p in converted if p.n_dims == d)
        if strict_dims and len(matching) != len(converted):
            wrong = [(p.name, p.n_dims) for p in converted if p.n_dims != d]
            raise DimensionError(
                f"{name}: ndim={d} does not match eager problems {wrong[:5]}; "
                "use cml.search_problems(...) for multi-dimensional suites"
            )
        if not matching:
            raise DimensionError(f"{name}: no problems have ndim={d}")
        by_dim_eager.append((d, matching))
    return final_kind, tuple(by_dim_eager)


def config(  # noqa: PLR0913
    *,
    problems: ProblemQuery | Sequence[object],
    epoch: int | Sequence[int] = 500,
    population: int | Sequence[int] = 50,
    ndim: int | Sequence[int] | None = None,
    kind: BenchmarkKind | None = None,
    trials: int = 10,
    stop: Stop | Mapping[str, Any] | None = None,
    metrics: object = None,
    epoch_metrics: EpochMetrics | None = None,
    exact_nfe: bool = True,
    strict_dims: bool = True,
) -> BenchmarkConfig:
    """Validate and freeze problems, budgets, stopping rules, and metrics into a ``BenchmarkConfig``."""
    checked_kind = _check_kind(kind)
    ndims, multi_dim = _check_ndims(ndim)
    final_kind, by_dim = _resolve_problems(
        "config",
        problems,
        ndims,
        checked_kind,
        strict_dims=strict_dims,
    )
    checked_profiles = _profiles(epoch, population)
    checked_trials = _positive_int("trials", trials)
    checked_stop = Stop.coerce(stop)
    metric_set = _instantiate_metrics(metrics)
    flat_problems = tuple(p for _, group in by_dim for p in group)
    return BenchmarkConfig(
        problems=flat_problems,
        kind=final_kind,
        profiles=checked_profiles,
        trials=checked_trials,
        ndims=ndims,
        problems_by_dim=by_dim,
        multi_dim=multi_dim,
        stop=checked_stop,
        metric_set=metric_set,
        epoch_metrics=epoch_metrics,
        exact_nfe=exact_nfe,
    )


def profile(
    algorithms: Mapping[str, Any] | Sequence[Any],
    config: BenchmarkConfig,
    *,
    name: str = "Benchmark",
    seed: int = 42,
) -> BenchmarkProfile:
    """Validate and freeze algorithms and seed against a reusable ``BenchmarkConfig``."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"benchmark name must be a non-empty str, got {name!r}")
    if not isinstance(config, BenchmarkConfig):
        raise TypeError(f"config must be a BenchmarkConfig, got {type(config).__name__}")
    checked_seed = _check_seed(seed)
    algo_map = normalize_algorithms(algorithms)
    return BenchmarkProfile(
        name=name,
        algorithms=tuple(algo_map.items()),
        config=config,
        seed=checked_seed,
    )


def _profiles(epoch: object, population: object) -> tuple[tuple[int, int], ...]:
    """Pair ``epoch`` and ``population`` into budget profiles (zip; scalars broadcast over sequences)."""
    if not _is_seq(epoch) and not _is_seq(population):
        return ((_positive_int("epoch", epoch), _positive_int("population", population)),)
    epochs = list(cast("Sequence[object]", epoch)) if _is_seq(epoch) else None
    pops = list(cast("Sequence[object]", population)) if _is_seq(population) else None
    if epochs is not None and pops is not None and len(epochs) != len(pops):
        raise ValueError(
            f"epoch and population sequences must have equal length, got {len(epochs)} and {len(pops)}"
        )
    if (epochs is None or len(epochs) == 0) and (pops is None or len(pops) == 0):
        raise ValueError("epoch and population sequences must not be empty")
    length = len(epochs) if epochs is not None else len(pops or [])
    epochs = epochs if epochs is not None else [epoch] * length
    pops = pops if pops is not None else [population] * length
    profiles = tuple(
        (_positive_int("epoch", e), _positive_int("population", p)) for e, p in zip(epochs, pops, strict=True)
    )
    if len(set(profiles)) != len(profiles):
        dups = sorted({pr for pr in profiles if profiles.count(pr) > 1})
        raise ValueError(f"duplicate (epoch, population) profiles {dups}; each budget may appear once")
    return profiles


def _instantiate_metrics(metrics: object) -> MetricSet | None:
    if metrics is None:
        return None
    if isinstance(metrics, MetricSet):
        return metrics
    if isinstance(metrics, type):
        return metrics_decorator(metrics)()
    raise TypeError(f"metrics must be a @metrics class or instance, got {type(metrics).__name__}")


@dataclass(frozen=True)
class Benchmark:
    """Validated immutable benchmark plan ready to run via ``execute()``."""

    profile: BenchmarkProfile
    save_populations: bool = False
    population_dtype: str = "float32"
    population_stride: int = 1

    def execute(
        self,
        *,
        njobs: int = -1,
        mode: ExecutionMode = "auto",
        path: str | Path | None = None,
        verbose: bool = False,
    ) -> BenchmarkResults:
        """Execute every ``(ndim, epoch, population)`` slice and optionally persist to HDF5."""
        cfg = self.profile.config
        algo_map = dict(self.profile.algorithms)
        dim_slices = cfg.problems_by_dim or ((None, cfg.problems),)

        # Build every runner first so an invalid mode or config fails before any slice runs.
        plan: list[tuple[int | None, list[Problem], BenchmarkRunner]] = []
        for dim, probs in dim_slices:
            for ep, pop in cfg.profiles:
                runner = BenchmarkRunner(
                    algorithms=algo_map,
                    epoch=ep,
                    pop_size=pop,
                    n_trials=cfg.trials,
                    n_jobs=njobs,
                    seed_base=self.profile.seed,
                    mode=mode,
                    exact_nfe=cfg.exact_nfe,
                    save_populations=self.save_populations,
                    population_dtype=self.population_dtype,
                    population_stride=self.population_stride,
                    stop=cfg.stop,
                    metric_set=cfg.metric_set,
                    epoch_metrics=cfg.epoch_metrics,
                )
                plan.append((dim, list(probs), runner))

        results: list[BenchmarkResult] = []
        for dim, probs, runner in plan:
            res = runner.run(probs, verbose=verbose, suite=self.profile.name)
            res.config["kind"] = cfg.kind
            if dim is not None:
                res.config["ndim"] = dim
            results.append(res)

        if path is not None:
            from cmenlab.reporting.hdf5_exporter import export_benchmark_to_hdf5  # noqa: PLC0415

            out = Path(path)
            if out.is_dir() or str(path).endswith("/"):
                out = out / f"{self.profile.name}.h5"
            export_benchmark_to_hdf5(results, out, include_populations=self.save_populations)
            for res in results:
                res.population_traces.clear()
            return BenchmarkResults(tuple(results), path=out)

        return BenchmarkResults(tuple(results), path=None)


def create(
    bench_profile: BenchmarkProfile,
    *,
    save_populations: bool = False,
    population_dtype: str = "float32",
    population_stride: int = 1,
) -> Benchmark:
    """Validate execution settings for a ``BenchmarkProfile`` and return a reusable ``Benchmark``."""
    if not isinstance(bench_profile, BenchmarkProfile):
        raise TypeError(f"bench_profile must be a BenchmarkProfile, got {type(bench_profile).__name__}")
    cfg = bench_profile.config
    algo_map = dict(bench_profile.algorithms)
    for ep, pop in cfg.profiles:
        BenchmarkRunner(
            algorithms=algo_map,
            epoch=ep,
            pop_size=pop,
            n_trials=cfg.trials,
            seed_base=bench_profile.seed,
            exact_nfe=cfg.exact_nfe,
            save_populations=save_populations,
            population_dtype=population_dtype,
            population_stride=population_stride,
            stop=cfg.stop,
            metric_set=cfg.metric_set,
            epoch_metrics=cfg.epoch_metrics,
        )

    return Benchmark(
        profile=bench_profile,
        save_populations=save_populations,
        population_dtype=population_dtype,
        population_stride=population_stride,
    )


__all__ = [
    "Benchmark",
    "BenchmarkConfig",
    "BenchmarkProfile",
    "BenchmarkResults",
    "config",
    "create",
    "profile",
]
