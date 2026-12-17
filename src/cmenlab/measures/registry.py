"""Public extension API: `@metric` marks a cell-scope method, `@metrics` turns a class into a MetricSet."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, TypeVar, cast

from cmenlab.measures import cost, dynamics, quality
from cmenlab.measures.base import Metric, MetricContext, TrialRecord

_MARK = "__cmenlab_metric_name__"
_F = TypeVar("_F", bound=Callable[..., Any])

DEFAULT_METRICS: tuple[Metric, ...] = (
    quality.BEST,
    quality.WORST,
    quality.MEAN,
    quality.MEDIAN,
    quality.STD,
    quality.IQR,
    quality.ERR_BEST,
    quality.ERR_MEAN,
    quality.ERR_MEDIAN,
    quality.ERR_STD,
    cost.SUCCESS_RATE_PCT,
    cost.NFE_TO_TARGET,
    cost.ERT,
    cost.AUC_NORM,
    cost.ECDF_AUC,
    cost.MEAN_NFE,
    cost.MEAN_TIME_S,
    dynamics.STOP_REASON_COUNTS,
    dynamics.EPOCH_SERIES,
    dynamics.MEAN_DIVERSITY,
    dynamics.FINAL_DIVERSITY,
    dynamics.MEAN_EXPLORATION_PCT,
    dynamics.MEAN_EXPLOITATION_PCT,
    dynamics.STAGNATION_EPOCHS,
    dynamics.POP_STD_FINAL,
    quality.X_ERR_MEAN,
    quality.FEAS_RATE_PCT,
    quality.MEAN_CV,
)


_DEFAULT_NAMES: frozenset[str] = frozenset(m.name for m in DEFAULT_METRICS)


def metric(name: str | None = None) -> Callable[[_F], _F]:
    """Mark a method `(self, trials, ctx) -> float | dict[str, float] | None` as a custom cell metric.

    The result is stored under `name` (default: the method name); a dict result stores each of its keys.
    Returning None omits the key(s), as `ScalarMetric` does for not-applicable values.
    A `name` equal to a default metric name is rejected unless that default is listed in the class's
    `exclude`: `exclude = ("best",)` plus `@metric("best")` is the documented override.
    """

    def deco(fn: _F) -> _F:
        setattr(fn, _MARK, name or getattr(fn, "__name__", ""))
        return fn

    return deco


@dataclass(frozen=True)
class _MethodMetric:
    name: str
    call: Callable[[Sequence[TrialRecord], MetricContext], float | dict[str, float] | None]

    def compute(self, trials: Sequence[TrialRecord], ctx: MetricContext) -> dict[str, float]:
        out = self.call(trials, ctx)
        if out is None:
            return {}
        if isinstance(out, dict):
            return {key: float(val) for key, val in out.items()}
        return {self.name: float(out)}


def _marked_names(klass: type) -> dict[str, str]:
    """attribute name -> metric name for every `@metric` method in the MRO (subclass declarations win)."""
    marked: dict[str, str] = {}
    for base in reversed(klass.__mro__):
        for attr, val in vars(base).items():
            mname = getattr(val, _MARK, None)
            if isinstance(mname, str):
                marked[attr] = mname
            else:
                marked.pop(attr, None)
    return marked


def _check_declaration(klass: type) -> None:
    """Reject unknown `exclude` names and `@metric` names that shadow a default without excluding it."""
    raw_exclude = getattr(klass, "exclude", ())
    exclude: tuple[str, ...] = (
        tuple(str(x) for x in raw_exclude) if isinstance(raw_exclude, (tuple, list)) else ()
    )
    unknown = sorted(set(exclude) - _DEFAULT_NAMES)
    if unknown:
        valid = ", ".join(sorted(_DEFAULT_NAMES))
        raise ValueError(f"{klass.__name__}.exclude has unknown metric names {unknown}; valid names: {valid}")
    for mname in _marked_names(klass).values():
        if mname in _DEFAULT_NAMES and mname not in exclude:
            raise ValueError(
                f"{klass.__name__}: @metric {mname!r} shadows the default metric {mname!r}; "
                f"add {mname!r} to {klass.__name__}.exclude to override it"
            )


class MetricSet:
    """Base of `@metrics` classes. Set `defaults=False` to start empty, `exclude=(names,)` to drop defaults.

    Validated when the class is created: unknown `exclude` names and `@metric` names that shadow a default
    (without being excluded) raise ValueError.

    `ref_algo`, `tol`, `feas_tol` override the context when not None.
    """

    defaults: bool = True
    exclude: tuple[str, ...] = ()
    ref_algo: str | None = None
    tol: float | None = None
    feas_tol: float | None = None

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        _check_declaration(cls)

    def resolved(self) -> list[Metric]:
        """DEFAULT_METRICS (unless disabled) minus `exclude`; `@metric` methods replace same-name entries."""
        table: dict[str, Metric] = {m.name: m for m in DEFAULT_METRICS} if self.defaults else {}
        for name in self.exclude:
            table.pop(name, None)
        for attr, mname in _marked_names(type(self)).items():
            table[mname] = _MethodMetric(mname, getattr(self, attr))
        return list(table.values())

    def compute_cell(self, trials: Sequence[TrialRecord], ctx: MetricContext) -> dict[str, float]:
        overrides: dict[str, Any] = {}
        if self.tol is not None:
            overrides["tol"] = self.tol
        if self.feas_tol is not None:
            overrides["feas_tol"] = self.feas_tol
        if self.ref_algo is not None:
            overrides["ref_algo"] = self.ref_algo
        if overrides:
            ctx = replace(ctx, **overrides)
        values: dict[str, float] = {}
        for m in self.resolved():
            out = m.compute(trials, ctx)
            if isinstance(m, _MethodMetric):
                # Dict keys are known only after compute: reject unexcluded default names
                for key in out:
                    if key in _DEFAULT_NAMES and key not in self.exclude:
                        raise ValueError(
                            f"custom metric {m.name!r} returned key {key!r}, which is a default metric name; "
                            f"exclude {key!r} to override it"
                        )
            values.update(out)
        return values


def metrics(cls: type) -> type[MetricSet]:
    """Make `cls` a MetricSet subclass (inherits DEFAULT_METRICS unless `defaults = False`)."""
    if issubclass(cls, MetricSet):
        return cls
    namespace = {"__module__": cls.__module__, "__qualname__": cls.__qualname__, "__doc__": cls.__doc__}
    return cast(
        "type[MetricSet]",
        type(cls.__name__, (cls, MetricSet), namespace),  # ty: ignore[unsupported-dynamic-base]
    )
