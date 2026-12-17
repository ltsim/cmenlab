"""Discovery helpers: find benchmark problems by group/kind and optimizers by family."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, overload

import menzoo as mz

from cmenlab.benchmarking.runner import ALGORITHM_REGISTRY
from cmenlab.problems.base import BenchmarkKind, DimensionError, Problem
from cmenlab.problems.cec_suite import CEC_EDITIONS, get_cec_edition_suite
from cmenlab.problems.enoppy_suite import (
    ENOPPY_GROUPS,
    get_all_enoppy_suite,
    get_enoppy_group,
    get_enoppy_suite,
)
from cmenlab.problems.opfunu_suite import get_opfunu_problem, get_opfunu_suite, get_shifted_opfunu_suite
from cmenlab.problems.registry import OPFUNU_SCALABLE, load_problem_suite
from cmenlab.problems.tsp_suite import get_tsp_suite

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

ProblemFilter = Literal["math", "cec", "eng", "tsp"]
OptimizerFilter = Literal["swarm", "evolutionary", "physics", "math", "bio"]

PROBLEM_FILTERS: tuple[str, ...] = ("math", "cec", "eng", "tsp")
OPTIMIZER_FILTERS: tuple[str, ...] = ("swarm", "evolutionary", "physics", "math", "bio")

_CONTINUOUS_GROUPS: frozenset[str] = frozenset(
    {
        "math",
        "opfunu",
        "opfunu-all",
        "all-opfunu",
        "shifted",
        "shifted-opfunu",
        "quick",
        "cec",
        "cec14",
        *CEC_EDITIONS,
    }
)
_CONSTRAINED_GROUPS: frozenset[str] = frozenset(
    {"eng", "enoppy", "enoppy-all", "all-enoppy", *ENOPPY_GROUPS}
)
_COMBINATORIAL_GROUPS: frozenset[str] = frozenset({"tsp", "combinatorial"})
_ALL_KNOWN_GROUPS: frozenset[str] = (
    _CONTINUOUS_GROUPS | _CONSTRAINED_GROUPS | _COMBINATORIAL_GROUPS | {"all", "standard"}
)


def _group_kind(group: str) -> BenchmarkKind | None:
    if group in _CONTINUOUS_GROUPS:
        return "continuous"
    if group in _CONSTRAINED_GROUPS:
        return "constrained"
    if group in _COMBINATORIAL_GROUPS:
        return "combinatorial"
    return None


def _normalize_group(raw: str) -> str:
    key = raw.lower().replace("_", "-")
    if key in ("cec14", "cec"):
        return "cec2014"
    if key in _ALL_KNOWN_GROUPS:
        return key
    raise ValueError(
        f"Unknown problem group {raw!r}. Choose from 'math', 'shifted', 'cec2005'..'cec2022', "
        f"'eng', 'eng-chemical', 'eng-process', 'eng-mechanical', 'tsp', 'quick'."
    )


def _check_filter(value: str | None, allowed: tuple[str, ...], kind: str) -> None:
    if value is not None and value not in allowed:
        raise ValueError(f"Unknown {kind} filter: {value!r}. Choose from {list(allowed)} or None.")


def _filter_to_group(filter_: str) -> str:
    return {"math": "math", "cec": "cec2014", "eng": "eng", "tsp": "tsp"}[filter_]


def _resolve_opfunu_scalable(ndim: int, *, strict_dims: bool) -> list[Problem]:
    if ndim < 2:
        raise DimensionError(f"opfunu 'math' problems require ndim >= 2, got ndim={ndim}")
    problems: list[Problem] = []
    for name in OPFUNU_SCALABLE:
        try:
            problems.append(get_opfunu_problem(name, ndim=ndim))
        except DimensionError:
            if strict_dims:
                raise
            continue
    if not problems:
        raise DimensionError(f"opfunu 'math' has no problems supporting ndim={ndim}")
    return problems


def _resolve_group(  # noqa: C901, PLR0911, PLR0912  # group dispatch table
    group: str,
    ndim: int | None,
    *,
    names: Sequence[str] | None,
    strict_dims: bool,
    tsp_path: str | Path | None,
) -> list[Problem]:
    if group in ("math", "opfunu-all", "all-opfunu"):
        d = 10 if ndim is None else ndim
        if names is not None:
            return [get_opfunu_problem(n, ndim=d) for n in names]
        return _resolve_opfunu_scalable(d, strict_dims=strict_dims)
    if group == "opfunu":
        d = 10 if ndim is None else ndim
        return get_opfunu_suite(selected_names=list(names) if names is not None else None, ndim=d)
    if group in ("shifted", "shifted-opfunu"):
        d = 10 if ndim is None else ndim
        if d < 2:
            raise DimensionError(f"shifted opfunu problems require ndim >= 2, got ndim={d}")
        return get_shifted_opfunu_suite(selected_names=list(names) if names is not None else None, ndim=d)
    if group == "quick":
        d = 10 if ndim is None else ndim
        return get_opfunu_suite(["Ackley01", "ShiftedAckley"], ndim=d)
    if group in CEC_EDITIONS:
        return get_cec_edition_suite(group, ndim=ndim, selected_names=names, strict_dims=strict_dims)
    if group in ENOPPY_GROUPS:
        if ndim is not None and strict_dims:
            raise DimensionError(
                f"Engineering group {group!r} has fixed physical dimensions and does not accept ndim={ndim}"
            )
        return get_enoppy_group(group)
    if group in ("eng", "enoppy-all", "all-enoppy"):
        if ndim is not None and strict_dims:
            raise DimensionError(
                f"Engineering group {group!r} has fixed physical dimensions and does not accept ndim={ndim}"
            )
        return get_all_enoppy_suite()
    if group == "enoppy":
        if ndim is not None and strict_dims:
            raise DimensionError(
                f"Engineering group {group!r} has fixed physical dimensions and does not accept ndim={ndim}"
            )
        return get_enoppy_suite(selected_names=list(names) if names is not None else None)
    if group in _COMBINATORIAL_GROUPS:
        if ndim is not None and strict_dims:
            raise DimensionError(
                f"Combinatorial group {group!r} has fixed instance sizes and does not accept ndim={ndim}"
            )
        return get_tsp_suite(selected_names=names, path=tsp_path)
    return load_problem_suite(
        suite_type=group,
        ndim=10 if ndim is None else ndim,
        selected_names=list(names) if names is not None else None,
    )


def _matches_exclude(prob: Problem, excluded: set[str]) -> bool:
    low = prob.name.lower()
    if low in excluded:
        return True
    parts = low.split("_")
    return any(part in excluded for part in parts)


@dataclass(frozen=True)
class ProblemQuery:
    """Lazy problem selection returned by ``search_problems`` when ``ndim`` is not given.

    Materializes per dimension inside ``@cml.benchmark(ndim=...)`` via ``resolve(ndim)``.
    Supports slicing (``query[:5]``) and direct iteration/length for convenience.
    """

    groups: tuple[str, ...]
    kind: BenchmarkKind | None
    names: tuple[str, ...] | None = None
    exclude: tuple[str, ...] | None = None
    slice_spec: slice | None = None
    tsp_path: str | Path | None = None

    def resolve(self, ndim: int | None = None, *, strict_dims: bool = True) -> list[Problem]:
        """Materialize ``Problem`` instances for ``ndim`` (or canonical defaults when ``None``)."""
        combined: list[Problem] = []
        for group in self.groups:
            combined.extend(
                _resolve_group(
                    group,
                    ndim,
                    names=self.names,
                    strict_dims=strict_dims,
                    tsp_path=self.tsp_path,
                )
            )
        if self.exclude is not None:
            excluded = {e.lower() for e in self.exclude}
            combined = [p for p in combined if not _matches_exclude(p, excluded)]
        if self.slice_spec is not None:
            combined = combined[self.slice_spec]
        return combined

    @overload
    def __getitem__(self, item: slice) -> ProblemQuery: ...
    @overload
    def __getitem__(self, item: int) -> Problem: ...
    def __getitem__(self, item: slice | int) -> ProblemQuery | Problem:
        if isinstance(item, slice):
            if self.slice_spec is not None:
                # Composing two slices lazily is rare; resolve when chained.
                return ProblemQuery(
                    groups=self.groups,
                    kind=self.kind,
                    names=self.names,
                    exclude=self.exclude,
                    slice_spec=item,
                    tsp_path=self.tsp_path,
                )
            return ProblemQuery(
                groups=self.groups,
                kind=self.kind,
                names=self.names,
                exclude=self.exclude,
                slice_spec=item,
                tsp_path=self.tsp_path,
            )
        return self.resolve(strict_dims=False)[item]

    def __iter__(self) -> Iterator[Problem]:
        return iter(self.resolve(strict_dims=False))

    def __len__(self) -> int:
        return len(self.resolve(strict_dims=False))

    def __bool__(self) -> bool:
        return len(self) > 0


@overload
def search_problems(
    *groups: str,
    filter: ProblemFilter | None = None,
    ndim: None = None,
    names: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    strict_dims: bool = True,
    path: str | Path | None = None,
) -> ProblemQuery: ...
@overload
def search_problems(
    *groups: str,
    filter: ProblemFilter | None = None,
    ndim: int | Sequence[int],
    names: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    strict_dims: bool = True,
    path: str | Path | None = None,
) -> list[Problem]: ...
def search_problems(  # noqa: PLR0913  # public discovery entry point
    *groups: str,
    filter: ProblemFilter | None = None,  # noqa: A002  # public API name
    ndim: int | Sequence[int] | None = None,
    names: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    strict_dims: bool = True,
    path: str | Path | None = None,
) -> ProblemQuery | list[Problem]:
    """Find benchmark problems by one or more compatible groups.

    Examples::

        cml.search_problems("math")                      # lazy ProblemQuery (37 scalable opfunu)
        cml.search_problems("math", "cec2019")           # combine continuous groups
        cml.search_problems("eng-mechanical")            # RWCO 2020 mechanical engineering (10)
        cml.search_problems("eng-chemical", "eng-process")
        cml.search_problems("tsp")                       # combinatorial TSP instances
        cml.search_problems("math", ndim=10)             # eager list[Problem] at 10-D

    Args:
        *groups: One or more problem group names: ``"math"``, ``"shifted"``, ``"cec"`` /
            ``"cec2005"``..``"cec2022"``, ``"eng"``, ``"eng-chemical"``, ``"eng-process"``,
            ``"eng-mechanical"``, ``"tsp"``, ``"quick"``. Mixing incompatible domains
            (continuous vs constrained engineering vs combinatorial) raises ``ValueError``.
        filter: Optional legacy category filter (``"math"``, ``"cec"``, ``"eng"``, ``"tsp"``).
        ndim: When ``None`` (default), returns a lazy ``ProblemQuery`` that ``@cml.benchmark``
            resolves per dimension. When given an ``int`` or sequence of ``int``, resolves
            eagerly and returns ``list[Problem]``.
        names: Restrict to explicit problem names within the selected group(s).
        exclude: Problem names to exclude (e.g. ``exclude=("LennardJones",)``).
        strict_dims: If ``True`` (default), raise ``DimensionError`` on any incompatible
            ``(problem, ndim)``; if ``False``, skip incompatible pairs.
        path: Directory containing ``.tsp``/``.atsp`` files when loading the ``"tsp"`` group.

    Raises:
        ValueError: Unknown group/filter or mixing incompatible benchmark domains.
        DimensionError: Requested ``ndim`` is incompatible with the selected problem group(s).
    """
    _check_filter(filter, PROBLEM_FILTERS, "problem")
    raw_groups = groups or ("all",)
    normalized = tuple(_normalize_group(g) for g in raw_groups)

    if filter is not None:
        mapped = _filter_to_group(filter)
        normalized = (mapped,) if normalized == ("all",) else tuple(
            g for g in normalized if _group_kind(g) == _group_kind(mapped)
        ) or (mapped,)

    kinds = {k for g in normalized if (k := _group_kind(g)) is not None}
    if len(kinds) > 1:
        raise ValueError(
            f"Cannot mix incompatible benchmark domains {sorted(kinds)} in search_problems{groups!r}. "
            "Define separate @cml.benchmark classes per domain."
        )
    query_kind = next(iter(kinds), None)

    query = ProblemQuery(
        groups=normalized,
        kind=query_kind,
        names=tuple(names) if names is not None else None,
        exclude=tuple(exclude) if exclude is not None else None,
        tsp_path=path,
    )
    if ndim is None:
        return query

    ndims = [ndim] if isinstance(ndim, int) else list(ndim)
    resolved: list[Problem] = []
    for d in ndims:
        resolved.extend(query.resolve(d, strict_dims=strict_dims))
    return resolved


def search_optimizer(
    name: str = "all",
    *,
    filter: OptimizerFilter | None = None,  # noqa: A002  # public API name
) -> list[str]:
    """Find registered optimizers by name or category."""
    _check_filter(filter, OPTIMIZER_FILTERS, "optimizer")
    if name != "all":
        if name not in ALGORITHM_REGISTRY:
            raise ValueError(f"Unknown optimizer {name!r}. Registered: {list(ALGORITHM_REGISTRY)}")
        names = [name]
    else:
        names = list(ALGORITHM_REGISTRY)
    if filter is None:
        return names
    return [n for n in names if _optimizer_category(ALGORITHM_REGISTRY[n].model_class) == filter]


def _optimizer_category(model_cls: type[Any]) -> str:
    category = getattr(model_cls, "CATEGORY", None)
    if isinstance(category, str):
        return category
    try:
        return str(mz.describe_optimizer(model_cls.__name__).taxonomy)
    except KeyError:
        return ""


__all__ = [
    "OPTIMIZER_FILTERS",
    "PROBLEM_FILTERS",
    "OptimizerFilter",
    "ProblemFilter",
    "ProblemQuery",
    "search_optimizer",
    "search_problems",
]
