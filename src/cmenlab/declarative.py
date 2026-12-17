"""Declarative API: `@benchmark(...)` declares a typed benchmark class, `run` executes it.

Examples::

    import cmenlab as cml

    @cml.benchmark(kind="continuous", ndim=(2, 5, 10), seed=42)
    class MathBenchmark:
        algorithms = "PSO", "GWO"
        problems = cml.search_problems("math", "cec2019")

    @cml.benchmark(kind="constrained", seed=42)
    class MechanicalBenchmark:
        algorithms = "PSO", "GWO"
        problems = cml.search_problems("eng-mechanical")

    @cml.benchmark(kind="combinatorial", seed=42)
    class TspBenchmark:
        algorithms = "PSO", "GWO"
        problems = cml.search_problems("tsp")

    results = cml.run(MathBenchmark, epoch=(20, 50), pop_size=(50, 20), n_trials=2)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypedDict, TypeVar, Unpack, cast, overload

from cmenlab.benchmarking.runner import ALGORITHM_REGISTRY, BenchmarkResult, BenchmarkRunner
from cmenlab.benchmarking.stop import Stop
from cmenlab.measures.registry import MetricSet
from cmenlab.measures.registry import metrics as metrics_decorator
from cmenlab.problems.adapt import problem
from cmenlab.problems.base import BENCHMARK_KINDS, BenchmarkKind, DimensionError, Problem, infer_problem_kind
from cmenlab.search import ProblemQuery

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from cmenlab.benchmarking.trial import EpochMetrics

_MARK = "__cmenlab_benchmark__"
_SPEC_ATTR = "__cmenlab_spec__"

_T = TypeVar("_T")


@dataclass(frozen=True)
class BenchmarkSpec:
    """Validated declaration read from a `@benchmark` class or instance."""

    name: str
    algorithms: tuple[str, ...]
    problems: tuple[Problem, ...]
    stop: Stop | None
    kind: BenchmarkKind = "continuous"
    ndims: tuple[int, ...] | None = None
    seed: int = 42
    problems_by_dim: tuple[tuple[int | None, tuple[Problem, ...]], ...] = ()
    multi_dim: bool = False


def _is_seq(value: object) -> bool:
    return isinstance(value, (tuple, list))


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
    if not isinstance(ndim, (tuple, list)):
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


def _check_algorithms(name: str, raw_algos: object) -> list[str]:
    """Validate ``algorithms``: a non-empty tuple/list of distinct registry names."""
    if isinstance(raw_algos, str) or not isinstance(raw_algos, (tuple, list)):
        raise TypeError(
            f"{name}.algorithms must be a tuple or list of registry names, e.g. algorithms = 'PSO', 'GWO'"
        )
    if not raw_algos:
        raise ValueError(f"{name}.algorithms is empty; valid names: {list(ALGORITHM_REGISTRY)}")
    unknown = [a for a in raw_algos if a not in ALGORITHM_REGISTRY]
    if unknown:
        raise ValueError(
            f"{name}.algorithms has unknown names {unknown}; valid names: {list(ALGORITHM_REGISTRY)}"
        )
    dup_algos = sorted({a for a in raw_algos if raw_algos.count(a) > 1})
    if dup_algos:
        raise ValueError(f"{name}.algorithms has duplicate names {dup_algos}; each algorithm may appear once")
    return [str(a) for a in raw_algos]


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
            f"{name}: cannot mix different benchmark kinds {sorted(inferred)} in one @benchmark. "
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
            f"{name}: benchmark declared kind={declared_kind!r}, "
            f"but problems query has kind={query.kind!r}"
        )
    effective_kind = declared_kind or query.kind
    if ndims is not None and effective_kind is not None and effective_kind != "continuous":
        raise DimensionError(
            f"{name}: kind={effective_kind!r} benchmarks have fixed dimensions "
            f"and do not accept ndim={ndims}"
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

    if not isinstance(raw_problems, (tuple, list)):
        raise TypeError(
            f"{name}.problems must be a ProblemQuery or list of Problem, got {type(raw_problems).__name__}"
        )
    if not raw_problems:
        raise ValueError(f"{name}.problems is empty; provide at least one Problem")
    try:
        converted = tuple(problem(p) for p in raw_problems)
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


def _read_spec(
    bench: object,
    *,
    kind: BenchmarkKind | None = None,
    ndim: int | Sequence[int] | None = None,
    seed: int = 42,
    strict_dims: bool = True,
) -> BenchmarkSpec:
    """Validate the declarative attributes of a benchmark class, instance, or ``BenchmarkSpec``."""
    if isinstance(bench, BenchmarkSpec):
        return bench
    existing = getattr(bench, _SPEC_ATTR, None)
    if isinstance(existing, BenchmarkSpec) and kind is None and ndim is None and seed == 42 and strict_dims:
        return existing

    name = getattr(bench, "name", None)
    if name is None:
        name = bench.__name__ if isinstance(bench, type) else type(bench).__name__
    if not isinstance(name, str) or not name:
        raise ValueError(f"benchmark name must be a non-empty str, got {name!r}")

    checked_kind = _check_kind(kind)
    ndims, multi_dim = _check_ndims(ndim)
    checked_seed = _check_seed(seed)
    raw_algos = _check_algorithms(name, getattr(bench, "algorithms", None))
    final_kind, by_dim = _resolve_problems(
        name,
        getattr(bench, "problems", None),
        ndims,
        checked_kind,
        strict_dims=strict_dims,
    )
    stop = Stop.coerce(getattr(bench, "stop", None))
    flat_problems = tuple(p for _, group in by_dim for p in group)
    return BenchmarkSpec(
        name=name,
        algorithms=tuple(raw_algos),
        problems=flat_problems,
        stop=stop,
        kind=final_kind,
        ndims=ndims,
        seed=checked_seed,
        problems_by_dim=by_dim,
        multi_dim=multi_dim,
    )


@overload
def benchmark(bench: _T) -> _T: ...
@overload
def benchmark(
    bench: None = None,
    *,
    kind: BenchmarkKind | None = None,
    ndim: int | Sequence[int] | None = None,
    seed: int = 42,
    strict_dims: bool = True,
) -> Callable[[_T], _T]: ...
def benchmark(
    bench: _T | None = None,
    *,
    kind: BenchmarkKind | None = None,
    ndim: int | Sequence[int] | None = None,
    seed: int = 42,
    strict_dims: bool = True,
) -> _T | Callable[[_T], _T]:
    """Validate and mark a class (or instance) as a benchmark.

    Works both bare (``@cml.benchmark``) and parameterized
    (``@cml.benchmark(kind="continuous", ndim=(2, 5, 10), seed=42)``).
    """

    def _decorate(target: _T) -> _T:
        spec = _read_spec(target, kind=kind, ndim=ndim, seed=seed, strict_dims=strict_dims)
        setattr(target, _MARK, True)
        setattr(target, _SPEC_ATTR, spec)
        return target

    if bench is not None:
        return _decorate(bench)
    return _decorate


def _profiles(epoch: object, pop_size: object) -> list[tuple[int, int]]:
    """Pair ``epoch`` and ``pop_size`` into budget profiles (zip; scalars broadcast over sequences)."""
    if not _is_seq(epoch) and not _is_seq(pop_size):
        return [(_positive_int("epoch", epoch), _positive_int("pop_size", pop_size))]
    epochs = list(cast("Sequence[object]", epoch)) if _is_seq(epoch) else None
    pops = list(cast("Sequence[object]", pop_size)) if _is_seq(pop_size) else None
    if epochs is not None and pops is not None and len(epochs) != len(pops):
        raise ValueError(
            f"epoch and pop_size sequences must have equal length, got {len(epochs)} and {len(pops)}"
        )
    if (epochs is None or len(epochs) == 0) and (pops is None or len(pops) == 0):
        raise ValueError("epoch and pop_size sequences must not be empty")
    length = len(epochs) if epochs is not None else len(pops or [])
    epochs = epochs if epochs is not None else [epoch] * length
    pops = pops if pops is not None else [pop_size] * length
    profiles = [
        (_positive_int("epoch", e), _positive_int("pop_size", p)) for e, p in zip(epochs, pops, strict=True)
    ]
    if len(set(profiles)) != len(profiles):
        dups = sorted({pr for pr in profiles if profiles.count(pr) > 1})
        raise ValueError(f"duplicate (epoch, pop_size) profiles {dups}; each budget may appear once")
    return profiles


def _instantiate_metrics(metrics: object) -> MetricSet | None:
    if metrics is None:
        return None
    if isinstance(metrics, MetricSet):
        return metrics
    if isinstance(metrics, type):
        return metrics_decorator(metrics)()
    raise TypeError(f"metrics must be a @metrics class or instance, got {type(metrics).__name__}")


class RunOptions(TypedDict, total=False):
    """Keyword options of `run` other than the budget; see `run` for their meaning."""

    metrics: object
    epoch_metrics: EpochMetrics | None
    n_trials: int
    n_jobs: int
    seed_base: int | None
    stop: Stop | Mapping[str, Any] | None
    populations: str | Path | None
    population_dtype: str
    population_stride: int
    verbose: bool
    suite: str | None


@overload
def run(  # ty: ignore[inconsistent-overload-implementation]
    bench: object, *, epoch: int = 500, pop_size: int = 50, **options: Unpack[RunOptions]
) -> BenchmarkResult: ...
@overload
def run(  # ty: ignore[inconsistent-overload-implementation]
    bench: object, *, epoch: Sequence[int], pop_size: int | Sequence[int] = 50, **options: Unpack[RunOptions]
) -> list[BenchmarkResult]: ...
@overload
def run(  # ty: ignore[inconsistent-overload-implementation]
    bench: object, *, epoch: int = 500, pop_size: Sequence[int], **options: Unpack[RunOptions]
) -> list[BenchmarkResult]: ...
def run(  # noqa: PLR0913  # public entry point; every option is keyword-only
    bench: object,
    *,
    metrics: object = None,
    epoch_metrics: EpochMetrics | None = None,
    epoch: int | Sequence[int] = 500,
    pop_size: int | Sequence[int] = 50,
    n_trials: int = 10,
    n_jobs: int = -1,
    seed_base: int | None = None,
    stop: Stop | Mapping[str, Any] | None = None,
    populations: str | Path | None = None,
    population_dtype: str = "float32",
    population_stride: int = 1,
    verbose: bool = False,
    suite: str | None = None,
) -> BenchmarkResult | list[BenchmarkResult]:
    """Execute a `@benchmark` declaration once per ``(ndim, epoch, pop_size)`` slice."""
    spec = _read_spec(bench)
    stop_rules = Stop.coerce(stop) if stop is not None else spec.stop
    metric_set = _instantiate_metrics(metrics)
    n_trials = _positive_int("n_trials", n_trials)
    profiles = _profiles(epoch, pop_size)
    multi = spec.multi_dim or _is_seq(epoch) or _is_seq(pop_size)
    label = suite if suite is not None else spec.name
    effective_seed = spec.seed if seed_base is None else _check_seed(seed_base)
    dim_slices = spec.problems_by_dim or ((None, spec.problems),)

    # Build every runner first so an invalid later profile fails before any earlier profile runs.
    plan: list[tuple[int | None, list[Problem], BenchmarkRunner]] = []
    for dim, probs in dim_slices:
        for ep, pop in profiles:
            runner = BenchmarkRunner(
                algorithms=list(spec.algorithms),
                epoch=ep,
                pop_size=pop,
                n_trials=n_trials,
                n_jobs=n_jobs,
                seed_base=effective_seed,
                stop=stop_rules,
                populations_path=populations if (populations is not None and not multi) else None,
                population_dtype=population_dtype,
                population_stride=population_stride,
                metric_set=metric_set,
                epoch_metrics=epoch_metrics,
                save_populations=populations is not None and multi,
            )
            plan.append((dim, list(probs), runner))

    results: list[BenchmarkResult] = []
    for dim, probs, runner in plan:
        res = runner.run(probs, verbose=verbose, suite=label)
        res.config["kind"] = spec.kind
        if dim is not None:
            res.config["ndim"] = dim
        results.append(res)

    if populations is not None and multi:
        from cmenlab.reporting.hdf5_exporter import export_populations_to_hdf5  # noqa: PLC0415

        export_populations_to_hdf5(results, populations)
        for res in results:
            res.population_traces.clear()

    return results if multi else results[0]


__all__ = ["BenchmarkSpec", "benchmark", "run"]
