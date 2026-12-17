import inspect
import sys
from collections.abc import Callable
from typing import Any

if sys.version_info >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

import enoppy.paper_based.rwco_2020 as rwco
import numpy as np

from cmenlab.problems.base import Problem

# Curated engineering design benchmark problems from Enoppy
ENOPPY_PROBLEMS = {
    "WeldedBeam": rwco.WeldedBeamDesignProblem,
    "TensionCompressionSpring": rwco.TensionCompressionSpringDesignProblem,
    "PressureVessel": rwco.PressureVesselDesignProblem,
    "ThreeBarTruss": rwco.ThreeBarTrussDesignProblem,
    "SpeedReducer": rwco.WeightMinimizationSpeedReducerProblem,
    "MultipleDiskClutchBrake": rwco.MultipleDiskClutchBrakeDesignProblem,
    "RollingElementBearing": rwco.p9,
}


class _PlanetaryGearTrainFixed(rwco.PlanetaryGearTrainDesignOptimizationProblem):  # type: ignore[misc]  # enoppy is untyped
    """PGTDOP with the upstream ``x[:6]`` unpacking bug corrected to ``x[:7]``.

    The class declares 9 decision variables and indexes ``x[7]``/``x[8]``, but
    its three evaluation methods unpack seven names from a six-element slice,
    so ``evaluate`` always raises ``ValueError``. The corrected slices below
    keep the upstream algebra untouched.
    """

    @override
    def get_objs(self, x: np.ndarray) -> np.ndarray:
        N1, N2, N3, N4, _, N6, _ = x[:7]
        i1 = N6 / N4
        i01 = 3.11
        i2 = N6 * (N1 * N3 + N2 * N4) / (N1 * N3 * (N6 - N4))
        i02 = 1.84
        iR = -(N2 * N6 / (N1 * N3))
        i0R = -3.11
        f1 = max([i1 - i01, i2 - i02, iR - i0R])
        return np.array([f1])

    @override
    def get_eq_cons(self, x: np.ndarray) -> np.ndarray:
        _, _, _, N4, _, N6, p = x[:7]
        return np.array([np.remainder(N6 - N4, p)])

    @override
    def get_ineq_cons(self, x: np.ndarray) -> np.ndarray:
        N1, N2, N3, N4, N5, N6, p = x[:7]
        m1 = self.mind[x[7]]
        m2 = self.mind[x[8]]
        gx = np.zeros(self.n_ineq_cons)
        gx[0] = m2 * (N6 + 2.5) - self.Dmax
        gx[1] = m1 * (N1 + N2) + m1 * (N2 + 2) - self.Dmax
        gx[2] = m2 * (N4 + N5) + m2 * (N5 + 2) - self.Dmax
        gx[3] = np.abs(m1 * (N1 + N2) - m2 * (N6 - N3)) - m1 - m2
        gx[4] = -((N1 + N2) * np.sin(np.pi / p) - N2 - 2 - self.dlt22)
        gx[5] = -((N6 - N3) * np.sin(np.pi / p) - N3 - 2 - self.dlt33)
        gx[6] = -((N4 + N5) * np.sin(np.pi / p) - N5 - 2 - self.dlt55)
        beta = np.arccos(((N6 - N3) ** 2 + (N4 + N5) ** 2 - (N3 + N5) ** 2) / (2 * (N6 - N3) * (N4 + N5)))
        if beta == beta.real:
            gx[7] = (N3 + N5 + 2 + self.dlt35) ** 2 - (
                (N6 - N3) ** 2 + (N4 + N5) ** 2 - 2 * (N6 - N3) * (N4 + N5) * np.cos(2 * np.pi / p - beta)
            )
        else:
            gx[7] = 1e6
        gx[8] = -(N6 - 2 * N3 - N4 - 4 - 2 * self.dlt34)
        gx[9] = -(N6 - N4 - 2 * N5 - 4 - 2 * self.dlt56)
        return gx


# Complete directory of RWCO 2020 real-world engineering problems
ALL_ENOPPY_PROBLEMS: dict[str, type] = {
    name: cls
    for name, cls in inspect.getmembers(rwco, inspect.isclass)
    if not name.startswith("_") and name not in ("Benchmark", "Problem", "Engineer")
}
_ORIGINAL_PGT = rwco.PlanetaryGearTrainDesignOptimizationProblem
for _pgt_name, _pgt_cls in list(ALL_ENOPPY_PROBLEMS.items()):
    if _pgt_cls is _ORIGINAL_PGT:
        ALL_ENOPPY_PROBLEMS[_pgt_name] = _PlanetaryGearTrainFixed


class _RavelEqCons:
    """Picklable wrapper flattening nested equality constraint arrays."""

    def __init__(self, fn: Callable[[np.ndarray], object]) -> None:
        self.fn = fn

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.fn(x)).ravel()


class _EnoppyViolation:
    """Picklable constraint violation evaluator for Enoppy problems."""

    def __init__(self, instance: object) -> None:
        self.instance = instance

    @staticmethod
    def _sum_cons(fn: object, x_arr: np.ndarray, *, is_eq: bool) -> float:
        if not callable(fn):
            return 0.0
        with np.errstate(invalid="ignore", divide="ignore"):
            raw = fn(x_arr)
            if raw is None:
                return 0.0
            arr = np.asarray(raw).ravel()
            if arr.size == 0 or (arr.dtype == object and all(v is None for v in arr)):
                return 0.0
            vals = np.asarray(arr, dtype=float)
            vals = np.nan_to_num(vals, nan=1e6, posinf=1e6, neginf=-1e6 if is_eq else 0.0)
            if is_eq:
                return float(np.sum(np.maximum(0.0, np.abs(vals) - 1e-6)))
            return float(np.sum(np.maximum(0.0, vals)))

    def __call__(self, x: np.ndarray) -> float:
        x_arr = np.asarray(x, dtype=float)
        amend = getattr(self.instance, "amend_position", None)
        x_eval = amend(x_arr) if callable(amend) else x_arr
        ineq = self._sum_cons(getattr(self.instance, "get_ineq_cons", None), x_eval, is_eq=False)
        eq = self._sum_cons(getattr(self.instance, "get_eq_cons", None), x_eval, is_eq=True)
        return ineq + eq


def _prepare_enoppy_instance(instance: Any) -> Any:  # noqa: ANN401  # enoppy Engineer instances are untyped
    """Apply the two upstream-shape repairs needed by Enoppy's Engineer API.

    - ``RobotGripperProblem`` declares ``_n_dims = 7`` while its bounds and every
      method use five variables; ``check_solution`` would reject every valid x.
    - ``RobotGripperProblem``/``SCPP`` return their equality constraints as a
      nested ``(1, n)`` array, which breaks the 1-D concatenation in
      ``Engineer.get_cons``.
    """
    if len(instance.lb) != instance.n_dims:
        instance._n_dims = len(instance.lb)  # noqa: SLF001  # upstream keeps the dimension count in _n_dims

    instance.get_eq_cons = _RavelEqCons(instance.get_eq_cons)
    return instance


def get_enoppy_problem(prob_name: str) -> Problem:
    """Instantiate a Problem from an Enoppy problem class name."""
    if prob_name in ENOPPY_PROBLEMS:
        cls = ENOPPY_PROBLEMS[prob_name]
    elif prob_name in ALL_ENOPPY_PROBLEMS:
        cls = ALL_ENOPPY_PROBLEMS[prob_name]
    else:
        cls = getattr(rwco, prob_name, None)
        if cls is None:
            raise KeyError(
                f"Enoppy problem '{prob_name}' not found. Available: {list(ENOPPY_PROBLEMS.keys())}"
            )

    return enoppy_problem(cls(), name=None, label=prob_name)


# RWCO 2020 engineering discipline groups (Kumar et al., 2020):
#   - eng-chemical  (p1-p7):   Industrial chemical processes
#   - eng-process   (p8-p14):  Process synthesis and design
#   - eng-mechanical (p15-p23 + RobotGripper): Mechanical and structural design
ENOPPY_GROUPS: dict[str, tuple[str, ...]] = {
    "eng-chemical": (
        "HeatExchangerNetworkDesignCase1Problem",
        "HeatExchangerNetworkDesignCase2Problem",
        "HaverlyPoolingProblem",
        "BlendingPoolingSeparationProblem",
        "PropaneIsobutaneNButaneNonsharpSeparationProblem",
        "OptimalOperationAlkylationUnitProblem",
        "ReactorNetworkDesignProblem",
    ),
    "eng-process": (
        "ProcessSynthesis01Problem",
        "ProcessSynthesisAndDesignProblem",
        "ProcessFlowSheetingProblem",
        "TwoReactorProblem",
        "ProcessSynthesis02Problem",
        "ProcessDesignProblem",
        "MultiProductBatchPlantProblem",
    ),
    "eng-mechanical": (
        "WeightMinimizationSpeedReducerProblem",
        "OptimalDesignIndustrialRefrigerationSystemProblem",
        "TensionCompressionSpringDesignProblem",
        "PressureVesselDesignProblem",
        "WeldedBeamDesignProblem",
        "ThreeBarTrussDesignProblem",
        "MultipleDiskClutchBrakeDesignProblem",
        "PlanetaryGearTrainDesignOptimizationProblem",
        "StepConePulleyProblem",
        "RobotGripperProblem",
    ),
}

_GROUP_CATEGORY: dict[str, str] = {
    "eng-chemical": "Enoppy-Chemical",
    "eng-process": "Enoppy-Process",
    "eng-mechanical": "Enoppy-Mechanical",
}


def _enoppy_category(cls: type) -> str:
    """Map an Enoppy problem class to its RWCO 2020 discipline category."""
    cls_name = (
        "PlanetaryGearTrainDesignOptimizationProblem" if cls is _PlanetaryGearTrainFixed else cls.__name__
    )
    for group, members in ENOPPY_GROUPS.items():
        if cls_name in members:
            return _GROUP_CATEGORY[group]
    return "Enoppy"


def enoppy_problem(instance: Any, *, name: str | None = None, label: str | None = None) -> Problem:  # noqa: ANN401  # enoppy Engineer instances are untyped
    """Wrap an Enoppy ``Engineer`` instance as a ``Problem`` (applying the upstream repairs).

    ``name`` defaults to ``Enoppy_<label or class name>_<D>D``.
    """
    if type(instance) is _ORIGINAL_PGT:  # swap in the corrected subclass; the instance state is untouched
        instance.__class__ = _PlanetaryGearTrainFixed
    instance = _prepare_enoppy_instance(instance)
    actual_ndim = len(instance.lb) if hasattr(instance, "lb") and len(instance.lb) > 0 else instance.n_dims

    return Problem(
        name=name or f"Enoppy_{label or type(instance).__name__}_{actual_ndim}D",
        fn=instance.evaluate,
        low=instance.lb,
        up=instance.ub,
        category=_enoppy_category(type(instance)),
        f_global=getattr(instance, "f_global", None),
        x_global=getattr(instance, "x_global", None),
        violation=_EnoppyViolation(instance),
    )


def get_enoppy_group(group: str) -> list[Problem]:
    """Load one RWCO 2020 engineering discipline group (``eng-chemical``, ``eng-process``, ``eng-mechanical``)."""  # noqa: E501
    key = group.lower().replace("_", "-")
    if key not in ENOPPY_GROUPS:
        raise ValueError(f"Unknown engineering group {group!r}. Choose from {list(ENOPPY_GROUPS)}.")
    return [get_enoppy_problem(name) for name in ENOPPY_GROUPS[key]]


def get_enoppy_suite(selected_names: list[str] | None = None) -> list[Problem]:
    """Retrieve list of Enoppy engineering benchmark problems."""
    names = selected_names or list(ENOPPY_PROBLEMS.keys())
    return [get_enoppy_problem(name) for name in names]


def get_all_enoppy_suite() -> list[Problem]:
    """Retrieve list of all unique Enoppy engineering benchmark problems."""
    seen_classes = set()
    unique_names = []
    for name, cls in sorted(ALL_ENOPPY_PROBLEMS.items()):
        if cls not in seen_classes:
            seen_classes.add(cls)
            unique_names.append(name)
    return [get_enoppy_problem(name) for name in unique_names]
