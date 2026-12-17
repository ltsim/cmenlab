"""Turn opfunu / enoppy / tsplib objects (or a ``Problem``) into a ``Problem`` ready to benchmark."""

from typing import Any

from cmenlab.problems.base import Problem
from cmenlab.problems.enoppy_suite import enoppy_problem
from cmenlab.problems.opfunu_batch import opfunu_problem
from cmenlab.problems.tsp_suite import tsp_problem


def problem(obj: Any, *, name: str | None = None) -> Problem:  # noqa: ANN401  # accepts any opfunu/enoppy/tsplib object
    """Convert an opfunu ``Benchmark``, enoppy ``Engineer``, or ``tsplib`` problem into a ``Problem``.

    A ``Problem`` is returned unchanged. Objects are recognised by their attributes (``lb``, ``ub`` and
    ``evaluate``; enoppy ones also have ``get_cons``; tsplib ones have ``get_weight`` and ``get_nodes``).
    ``name`` defaults to ``<Library>_<ClassName>_<D>D``, e.g. ``Opfunu_Ackley01_10D``.

    Raises:
        TypeError: ``obj`` is neither a ``Problem`` nor an opfunu/enoppy/tsplib object.
    """
    if isinstance(obj, Problem):
        return obj
    if hasattr(obj, "get_weight") and hasattr(obj, "get_nodes"):
        return tsp_problem(obj, name=name)
    if not all(hasattr(obj, a) for a in ("lb", "ub", "evaluate")):
        raise TypeError(
            f"cannot build a problem from {type(obj).__name__}: expected Problem or opfunu/enoppy/tsplib"
        )
    if hasattr(obj, "get_cons"):
        return enoppy_problem(obj, name=name)
    return opfunu_problem(obj, name=name or f"Opfunu_{type(obj).__name__}_{len(obj.lb)}D", category="Opfunu")
