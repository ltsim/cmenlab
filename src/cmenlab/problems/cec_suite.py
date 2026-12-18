"""IEEE CEC Competition benchmark problem suite adapter (all 11 editions in ``opfunu.cec_based``)."""

from __future__ import annotations

import importlib
import inspect
from typing import TYPE_CHECKING, Any

import opfunu.cec_based.cec2014 as c14

from cmenlab.problems.base import DimensionError
from cmenlab.problems.opfunu_batch import opfunu_problem

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cmenlab.problems.base import Problem

CEC_EDITIONS: tuple[str, ...] = (
    "cec2005",
    "cec2008",
    "cec2010",
    "cec2013",
    "cec2014",
    "cec2015",
    "cec2017",
    "cec2019",
    "cec2020",
    "cec2021",
    "cec2022",
)
CEC_SUPPORTED_DIMS: frozenset[int] = frozenset({10, 20, 30, 50, 100})  # dimensions CEC2014 defines
CEC_EPOCHS: tuple[int, ...] = (10, 50, 100, 250, 500, 1000, 2000, 5000)
CEC_POPULATION: tuple[int, ...] = (5000, 1000, 500, 200, 100, 50, 25, 10)

CEC_2014_PROBLEMS: dict[str, Any] = {f"F{i}": getattr(c14, f"F{i}2014") for i in range(1, 31)}
for _i in range(1, 31):
    _cls = CEC_2014_PROBLEMS[f"F{_i}"]
    CEC_2014_PROBLEMS[f"F{_i}2014"] = _cls
    CEC_2014_PROBLEMS[f"CEC14_F{_i}"] = _cls
    CEC_2014_PROBLEMS[f"CEC2014_F{_i}"] = _cls


def _normalize_edition(edition: str) -> str:
    key = edition.lower().replace("-", "").replace("_", "")
    if key in ("cec", "cec14"):
        return "cec2014"
    if key not in CEC_EDITIONS:
        raise ValueError(f"Unknown CEC edition {edition!r}. Choose from {list(CEC_EDITIONS)}.")
    return key


def _edition_classes(edition: str) -> list[tuple[str, type]]:
    """Return ``(short_name, cls)`` pairs like ``('F1', F12019)`` sorted by function number."""
    year = edition[3:]
    mod = importlib.import_module(f"opfunu.cec_based.{edition}")
    found: list[tuple[int, str, type]] = []
    for name, cls in inspect.getmembers(mod, inspect.isclass):
        if name.startswith("F") and name.endswith(year) and name[1 : -len(year)].isdigit():
            idx = int(name[1 : -len(year)])
            found.append((idx, f"F{idx}", cls))
    found.sort(key=lambda item: item[0])
    return [(short, cls) for _, short, cls in found]


def _instantiate_cec(cls: type, edition: str, ndim: int | None) -> Any:  # noqa: ANN401  # opfunu instances
    """Instantiate one CEC function at ``ndim`` (or canonical default when ``ndim is None``)."""
    default_inst = cls()
    if ndim is None:
        return default_inst
    if isinstance(ndim, bool) or not isinstance(ndim, int) or ndim < 1:
        raise DimensionError(f"ndim must be a positive integer, got {ndim!r}")

    changeable = bool(getattr(default_inst, "dim_changeable", False))
    dim_default = int(getattr(default_inst, "dim_default", len(default_inst.lb)))
    dim_supported = getattr(default_inst, "dim_supported", None)

    if not changeable:
        if ndim != dim_default:
            raise DimensionError(
                f"{edition.upper()} {cls.__name__} is fixed at ndim={dim_default}, not ndim={ndim}"
            )
        return default_inst

    if dim_supported and ndim not in dim_supported:
        raise DimensionError(
            f"{edition.upper()} {cls.__name__} only supports ndim in {list(dim_supported)}, got ndim={ndim}"
        )
    try:
        inst = cls(ndim=ndim)
    except Exception as exc:
        raise DimensionError(f"{edition.upper()} {cls.__name__} does not support ndim={ndim}: {exc}") from exc
    if len(inst.lb) != ndim:
        raise DimensionError(
            f"{edition.upper()} {cls.__name__} only exists in {len(inst.lb)}-D, not {ndim}-D"
        )
    return inst


def get_cec_edition_suite(
    edition: str,
    *,
    ndim: int | None = None,
    selected_names: Sequence[str] | None = None,
    strict_dims: bool = True,
) -> list[Problem]:
    """Load any IEEE CEC edition in ``opfunu.cec_based`` (``cec2005``..``cec2022``).

    When ``ndim is None``, every function uses its canonical ``dim_default`` (e.g. full 10-function
    CEC2019: 9D, 16D, 18D, and 7x10D). When ``ndim`` is given and ``strict_dims=True``, any function
    incompatible with ``ndim`` raises ``DimensionError``; with ``strict_dims=False``, incompatible
    functions are skipped (raising ``DimensionError`` only if none remain).
    """
    ed = _normalize_edition(edition)
    year = ed[3:]
    short_tag = f"CEC{year[2:]}"
    category = ed.upper()
    entries = _edition_classes(ed)

    if selected_names is not None:
        wanted = {n.upper().replace("-", "_") for n in selected_names}
        entries = [
            (short, cls)
            for short, cls in entries
            if short in wanted
            or cls.__name__.upper() in wanted
            or f"{short_tag}_{short}" in wanted
            or f"{category}_{short}" in wanted
        ]

    problems: list[Problem] = []
    skipped_errors: list[str] = []
    for _, cls in entries:
        try:
            inst = _instantiate_cec(cls, ed, ndim)
        except DimensionError as exc:
            if strict_dims:
                raise
            skipped_errors.append(str(exc))
            continue
        actual_d = len(inst.lb)
        problems.append(opfunu_problem(inst, name=f"{short_tag}_{inst.name}_{actual_d}D", category=category))

    if not problems and ndim is not None:
        detail = skipped_errors[0] if skipped_errors else f"no problems matched in {category}"
        raise DimensionError(f"{category} has no problems supporting ndim={ndim}: {detail}")
    return problems


def _check_cec14_name(prob_name: str) -> None:
    if prob_name.upper().replace("-", "_") not in CEC_2014_PROBLEMS and not hasattr(c14, prob_name):
        raise KeyError(
            f"CEC problem '{prob_name}' not found. Available: {list(CEC_2014_PROBLEMS.keys())[:15]}..."
        )


def get_cec_problem(prob_name: str, ndim: int = 10) -> Problem:
    """Instantiate a Problem for a given CEC 2014 function."""
    _check_cec14_name(prob_name)
    return get_cec_edition_suite("cec2014", ndim=ndim, selected_names=[prob_name])[0]


def get_cec_suite(selected_names: list[str] | None = None, ndim: int = 10) -> list[Problem]:
    """Retrieve list of IEEE CEC 2014 benchmark problems."""
    names = selected_names or ["F1", "F3", "F4", "F5", "F7", "F8", "F10", "F11"]
    for name in names:
        _check_cec14_name(name)
    return get_cec_edition_suite("cec2014", ndim=ndim, selected_names=names)
