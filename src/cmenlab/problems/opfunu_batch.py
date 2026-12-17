"""opfunu objects as ``Problem`` arguments: the numba batch kernel when it is safe, a verified optimum."""

from collections.abc import Callable
from typing import Any

import numpy as np

from cmenlab.problems.base import Problem


def opfunu_objective(instance: Any) -> tuple[Callable[[np.ndarray], Any], bool]:  # noqa: ANN401
    """Return ``(fn, vectorized)`` for an opfunu-like object.

    ``_evaluate_batch`` is private opfunu API, so it is used only when two probe points give the same
    values as ``evaluate``; stochastic functions and plain wrappers fall back to one call per row.
    """
    batch = getattr(instance, "_evaluate_batch", None)
    if batch is not None:
        low, up = np.asarray(instance.lb, dtype=float), np.asarray(instance.ub, dtype=float)
        probe = np.array([low + 0.3 * (up - low), low + 0.8 * (up - low)])
        try:
            expected = [instance.evaluate(row) for row in probe]
            if np.allclose(batch(probe), expected, equal_nan=True):
                return batch, True
        except Exception:  # noqa: BLE001, S110  # opfunu kernels raise varied errors; use evaluate
            pass
    return instance.evaluate, False


def known_optimum(instance: Any) -> tuple[float | None, np.ndarray | None]:  # noqa: ANN401
    """``(f_global, x_global)`` when ``evaluate(x_global)`` matches ``f_global``, else ``(None, None)``.

    opfunu stores many optima for 2-D only (EggHolder at 10-D declares the 2-D value), and noisy functions
    never match; an optimum that cannot be checked would make error and success metrics wrong, so it is
    dropped and those metrics become NaN.
    """
    f_global, x_global = getattr(instance, "f_global", None), getattr(instance, "x_global", None)
    if f_global is None or x_global is None:
        return None, None
    x = np.asarray(x_global, dtype=float).ravel()
    if x.shape != (len(instance.lb),):
        return None, None
    try:
        value = float(np.asarray(instance.evaluate(x), dtype=float).ravel()[0])
    except Exception:  # noqa: BLE001  # opfunu raises varied errors; an unchecked optimum is dropped
        return None, None
    if not np.isclose(value, float(f_global), rtol=1e-6, atol=1e-4):
        return None, None
    return float(f_global), x


def opfunu_problem(instance: Any, *, name: str, category: str = "Opfunu") -> Problem:  # noqa: ANN401
    """Build a ``Problem`` from an opfunu-like object using ``opfunu_objective`` and ``known_optimum``."""
    fn, vectorized = opfunu_objective(instance)
    f_global, x_global = known_optimum(instance)
    return Problem(
        name=name,
        fn=fn,
        low=instance.lb,
        up=instance.ub,
        vectorized=vectorized,
        category=category,
        f_global=f_global,
        x_global=x_global,
    )
