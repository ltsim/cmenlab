import inspect
from dataclasses import replace
from typing import Any

import numpy as np
import opfunu.name_based as ob

from cmenlab.problems.base import Problem
from cmenlab.problems.opfunu_batch import opfunu_problem


class Sphere:
    """Canonical Sphere unimodal benchmark function f(x) = sum(x_i^2)."""

    def __init__(self, ndim: int = 10) -> None:
        self.ndim = ndim
        self.lb = np.full(ndim, -100.0)
        self.ub = np.full(ndim, 100.0)
        self.f_global = 0.0
        self.x_global = np.zeros(ndim)

    def evaluate(self, x: np.ndarray) -> float:
        return float(np.sum(np.asarray(x, dtype=float) ** 2))


class Rastrigin:
    """Canonical Rastrigin multimodal benchmark function."""

    def __init__(self, ndim: int = 10) -> None:
        self.ndim = ndim
        self.lb = np.full(ndim, -5.12)
        self.ub = np.full(ndim, 5.12)
        self.f_global = 0.0
        self.x_global = np.zeros(ndim)

    def evaluate(self, x: np.ndarray) -> float:
        x_arr = np.asarray(x, dtype=float)
        return float(10.0 * len(x_arr) + np.sum(x_arr**2 - 10.0 * np.cos(2.0 * np.pi * x_arr)))


class Rosenbrock:
    """Canonical Rosenbrock banana-valley benchmark function."""

    def __init__(self, ndim: int = 10) -> None:
        self.ndim = ndim
        self.lb = np.full(ndim, -30.0)
        self.ub = np.full(ndim, 30.0)
        self.f_global = 0.0
        self.x_global = np.ones(ndim)

    def evaluate(self, x: np.ndarray) -> float:
        x_arr = np.asarray(x, dtype=float)
        return float(np.sum(100.0 * (x_arr[1:] - x_arr[:-1] ** 2) ** 2 + (x_arr[:-1] - 1.0) ** 2))


class ShiftedOpfunuFunction:
    """Universal shifted wrapper for Opfunu functions to eliminate zero-bias.

    f_shifted(x) = f_base(x - o)
    where o is a non-zero shift vector within domain boundaries.
    Global optimum is displaced from origin x* = o != 0.
    """

    def __init__(
        self,
        base_cls_or_instance: Any,  # noqa: ANN401  # opfunu classes and instances are untyped
        ndim: int = 10,
        shift_ratio: float = 0.35,
        shift_vector: np.ndarray | None = None,
        shift_seed: int | None = None,
    ) -> None:
        if isinstance(base_cls_or_instance, type):
            self.base = _instance(base_cls_or_instance, ndim)
        else:
            self.base = base_cls_or_instance
        self.ndim = ndim
        self.lb = np.asarray(self.base.lb, dtype=float)
        self.ub = np.asarray(self.base.ub, dtype=float)

        base_x_global = getattr(self.base, "x_global", None)
        if base_x_global is not None and np.asarray(base_x_global).shape == (ndim,):
            base_opt: np.ndarray | None = np.asarray(base_x_global, dtype=float)
        else:
            base_opt = None

        if shift_vector is not None:
            self.x_shift = np.asarray(shift_vector, dtype=float)
        elif shift_seed is not None:
            offset = base_opt if base_opt is not None else 0.0
            shift_lo = self.lb - offset
            shift_hi = self.ub - offset
            center = 0.5 * (shift_lo + shift_hi)
            half = 0.5 * (shift_hi - shift_lo)
            scale = float(np.clip(shift_ratio, 1e-12, 1.0 - 1e-12))
            rng = np.random.default_rng(shift_seed)
            self.x_shift = rng.uniform(center - scale * half, center + scale * half)
        else:
            # Deterministic shift away from coordinate origin inside domain
            self.x_shift = self.lb + shift_ratio * (self.ub - self.lb)
            # Ensure no element is zero
            self.x_shift = np.where(np.isclose(self.x_shift, 0.0), 1.0, self.x_shift)

        if base_opt is not None:
            self.x_global = base_opt + self.x_shift
        else:
            self.x_global = self.x_shift.copy()

        self.f_global = getattr(self.base, "f_global", 0.0)

    def evaluate(self, x: np.ndarray) -> float:
        x_arr = np.asarray(x, dtype=float)
        res = self.base.evaluate(x_arr - self.x_shift)
        if isinstance(res, (list, tuple, np.ndarray)):
            return float(res[0])
        return float(res)


# Curated deterministic standard opfunu functions (unimodal, multimodal, and shifted)
OPFUNU_STANDARD_FUNCS = {
    "Ackley01": ob.Ackley01,
    "ShiftedAckley": ob.Ackley01,  # Ackley01 shifted to x* = 10 (see get_opfunu_problem)
    "Sphere": Sphere,
    "Rastrigin": Rastrigin,
    "Rosenbrock": Rosenbrock,
    "Alpine01": ob.Alpine01,
    "ChungReynolds": ob.ChungReynolds,
    "Csendes": ob.Csendes,
    "DixonPrice": ob.DixonPrice,
    "Griewank": ob.Griewank,
    "Salomon": ob.Salomon,
    "Zacharov": ob.Zacharov,
}

# Stochastic opfunu functions (contain random noise terms; excluded from deterministic suites)
OPFUNU_STOCHASTIC_FUNCS: dict[str, type] = {
    "Quartic": ob.Quartic,
    "XinSheYang01": ob.XinSheYang01,
}


# Complete directory of 125 analytical Opfunu functions
ALL_OPFUNU_FUNCS: dict[str, type] = {
    name: cls
    for name, cls in inspect.getmembers(ob, inspect.isclass)
    if not name.startswith("_") and name not in ("Benchmark", "FuncBenchmark", "CecBenchmark")
}


def _clean_opfunu_name(func_name: str) -> tuple[str, bool]:
    """Extract clean base name and whether it is a shifted problem."""
    name = func_name
    is_shifted = False
    if name.lower().startswith("shifted"):
        is_shifted = True
        name = name[7:].lstrip("_-")
        if name.lower().startswith("opfunu"):
            name = name[6:].lstrip("_-")
    elif name.lower().startswith("opfunu"):
        name = name[6:].lstrip("_-")

    if "_" in name and name.split("_")[-1].upper().endswith("D"):
        name = "_".join(name.split("_")[:-1])
    return name, is_shifted


def _instance(cls: type, ndim: int) -> Any:  # noqa: ANN401  # opfunu instances are untyped
    """``cls(ndim=ndim)``; raises ``DimensionError`` when the function does not support ``ndim``."""
    from cmenlab.problems.base import DimensionError  # noqa: PLC0415

    if isinstance(ndim, bool) or not isinstance(ndim, int) or ndim < 1:
        raise DimensionError(f"ndim must be a positive integer, got {ndim!r}")
    try:
        instance = cls(ndim=ndim)
    except ValueError as exc:
        raise DimensionError(
            f"opfunu {cls.__name__} does not support ndim={ndim} (opfunu requires ndim >= 2): {exc}"
        ) from exc
    except Exception as exc:  # fixed-dim opfunu constructors may reject ndim kwarg
        instance = cls()
        if len(instance.lb) != ndim:
            raise DimensionError(
                f"opfunu {cls.__name__} only exists in {len(instance.lb)}-D, not {ndim}-D"
            ) from exc

    dim_supported = getattr(instance, "dim_supported", None)
    if dim_supported and ndim not in dim_supported:
        lo, hi = min(dim_supported), max(dim_supported)
        raise DimensionError(
            f"opfunu {cls.__name__} only supports ndim in [{lo}..{hi}], got ndim={ndim}"
        )
    if len(instance.lb) != ndim:
        raise DimensionError(f"opfunu {cls.__name__} only exists in {len(instance.lb)}-D, not {ndim}-D")
    return instance


def get_opfunu_problem(func_name: str, ndim: int = 10) -> Problem:
    """Instantiate a Problem from an Opfunu function class name or Shifted<Func>."""
    base_name, is_shifted = _clean_opfunu_name(func_name)

    if is_shifted:
        if base_name in ("Ackley", "Ackley01"):  # optimum at x = 10; f(0) is about 17.29
            shifted_ackley = ShiftedOpfunuFunction(ob.Ackley01, ndim=ndim, shift_vector=np.full(ndim, 10.0))
            return opfunu_problem(shifted_ackley, name=f"Opfunu_ShiftedAckley_{ndim}D", category="Opfunu")
        return get_shifted_opfunu_problem(base_name, ndim=ndim)

    if base_name in OPFUNU_STANDARD_FUNCS:
        cls = OPFUNU_STANDARD_FUNCS[base_name]
    elif base_name in OPFUNU_STOCHASTIC_FUNCS:
        cls = OPFUNU_STOCHASTIC_FUNCS[base_name]
    elif base_name in ALL_OPFUNU_FUNCS:
        cls = ALL_OPFUNU_FUNCS[base_name]
    else:
        # Fall back to finding class in opfunu.name_based directly
        cls = getattr(ob, base_name, None)
        if cls is None:
            raise KeyError(
                f"Opfunu function '{func_name}' (parsed as '{base_name}') not found. "
                f"Available: {list(OPFUNU_STANDARD_FUNCS.keys())}"
            )

    instance = _instance(cls, ndim)
    return opfunu_problem(instance, name=f"Opfunu_{base_name}_{ndim}D", category="Opfunu")


def get_opfunu_suite(
    selected_names: list[str] | None = None,
    ndim: int = 10,
) -> list[Problem]:
    """Retrieve list of Opfunu benchmark problems."""
    names = selected_names or list(OPFUNU_STANDARD_FUNCS.keys())
    return [get_opfunu_problem(name, ndim=ndim) for name in names]


def get_shifted_opfunu_problem(
    func_name: str,
    ndim: int = 10,
    shift_ratio: float = 0.35,
    shift_vector: np.ndarray | None = None,
    shift_seed: int | None = None,
) -> Problem:
    """Instantiate a shifted Problem from an Opfunu function to eliminate zero-bias."""
    if func_name in OPFUNU_STANDARD_FUNCS and func_name != "ShiftedAckley":
        cls = OPFUNU_STANDARD_FUNCS[func_name]
    elif func_name in OPFUNU_STOCHASTIC_FUNCS:
        cls = OPFUNU_STOCHASTIC_FUNCS[func_name]
    else:
        cls = getattr(ob, func_name, None)
        if cls is None:
            raise KeyError(f"Opfunu function '{func_name}' not found.")

    shifted_inst = ShiftedOpfunuFunction(
        cls, ndim=ndim, shift_ratio=shift_ratio, shift_vector=shift_vector, shift_seed=shift_seed
    )
    return opfunu_problem(shifted_inst, name=f"Shifted_Opfunu_{func_name}_{ndim}D", category="ShiftedOpfunu")


def get_shifted_opfunu_suite(
    selected_names: list[str] | None = None,
    ndim: int = 10,
    shift_ratio: float = 0.35,
    n_shifts: int = 1,
    shift_seed: int = 42,
) -> list[Problem]:
    """Retrieve list of shifted Opfunu benchmark problems."""
    if n_shifts < 1:
        raise ValueError(f"n_shifts must be >= 1, got {n_shifts}")
    # Exclude already shifted Ackley alias to avoid double shifting
    names = selected_names or [k for k in OPFUNU_STANDARD_FUNCS if k != "ShiftedAckley"]
    if n_shifts == 1:
        return [get_shifted_opfunu_problem(name, ndim=ndim, shift_ratio=shift_ratio) for name in names]
    return [
        replace(
            get_shifted_opfunu_problem(name, ndim=ndim, shift_ratio=shift_ratio, shift_seed=shift_seed + idx),
            name=f"Shifted_Opfunu_{name}_{ndim}D_s{idx:02d}",
        )
        for name in names
        for idx in range(n_shifts)
    ]
