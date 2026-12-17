"""Problem registry and loader for Opfunu, Shifted, Enoppy, and CEC benchmark suites."""

from __future__ import annotations

from typing import TYPE_CHECKING

import enoppy.paper_based.rwco_2020 as rwco

from cmenlab.problems.cec_suite import (
    CEC_2014_PROBLEMS,
    CEC_SUPPORTED_DIMS,
    get_cec_problem,
    get_cec_suite,
)
from cmenlab.problems.enoppy_suite import (
    ALL_ENOPPY_PROBLEMS,
    ENOPPY_PROBLEMS,
    get_all_enoppy_suite,
    get_enoppy_problem,
    get_enoppy_suite,
)
from cmenlab.problems.opfunu_suite import (
    OPFUNU_STANDARD_FUNCS,
    get_opfunu_problem,
    get_opfunu_suite,
    get_shifted_opfunu_suite,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cmenlab.problems.base import Problem


# 37 deterministic scalable Opfunu functions (the noisy Quartic and XinSheYang01 are left out)
OPFUNU_SCALABLE = [
    "AMGM",
    "Ackley01",
    "Alpine01",
    "Alpine02",
    "Brown",
    "ChungReynolds",
    "Cigar",
    "CosineMixture",
    "Csendes",
    "Deb01",
    "Deb03",
    "Deceptive",
    "DeflectedCorrugatedSpring",
    "DixonPrice",
    "DropWave",
    "EggHolder",
    "Exponential",
    "Griewank",
    "Infinity",
    "Katsuura",
    "LennardJones",
    "Levy03",
    "Mishra01",
    "Mishra02",
    "Mishra07",
    "Mishra11",
    "MultiModal",
    "NeedleEye",
    "OddSquare",
    "Parsopoulos",
    "Qing",
    "Quintic",
    "Rana",
    "Salomon",
    "YaoLiu04",
    "Zacharov",
    "ZeroSum",
]


# suite_type -> problem category it restricts selected_names to (None = no restriction).
_SUITE_CATEGORY: dict[str, str | None] = {
    "standard": None,
    "quick": None,
    "all": None,
    "opfunu": "opfunu",
    "opfunu-all": "opfunu",
    "all-opfunu": "opfunu",
    "shifted": "opfunu",
    "shifted-opfunu": "opfunu",
    "enoppy": "enoppy",
    "enoppy-all": "enoppy",
    "all-enoppy": "enoppy",
    "cec": "cec",
    "cec2014": "cec",
    "cec14": "cec",
}


def _problem_kind(name: str) -> str:
    """Classify a problem name as 'cec', 'enoppy' or 'opfunu'."""
    if name.upper().replace("-", "_") in CEC_2014_PROBLEMS or name.startswith(("CEC14_", "CEC2014_")):
        return "cec"
    if name in ENOPPY_PROBLEMS or name in ALL_ENOPPY_PROBLEMS or hasattr(rwco, name):
        return "enoppy"
    return "opfunu"


def _split_selected(
    suite_type: str,
    category: str | None,
    selected_names: Sequence[str],
) -> tuple[list[str], list[str], list[str]]:
    """Split names into (opfunu, cec, enoppy) lists, enforcing the suite's category filter."""
    buckets: dict[str, list[str]] = {"opfunu": [], "cec": [], "enoppy": []}
    for name in selected_names:
        kind = _problem_kind(name)
        if category is not None and kind != category:
            raise ValueError(
                f"Problem '{name}' ({kind} category) does not belong to suite_type '{suite_type}' "
                f"({category} category)."
            )
        buckets[kind].append(name)
    return buckets["opfunu"], buckets["cec"], buckets["enoppy"]


def load_problem_suite(  # noqa: C901, PLR0911, PLR0912  # suite-name dispatch table; one branch per suite
    suite_type: str = "standard",
    ndim: int | Sequence[int] = 10,
    selected_names: list[str] | None = None,
) -> list[Problem]:
    """Load benchmark problem suite based on type and dimension(s).

    Args:
        suite_type: 'standard' (curated Opfunu + Enoppy),
                    'opfunu' (curated Opfunu continuous),
                    'opfunu-all' (the 37 deterministic scalable Opfunu functions, each in the
                    requested dimensions it exists in),
                    'shifted' (shifted zero-bias Opfunu functions),
                    'enoppy' (curated Enoppy engineering problems),
                    'enoppy-all' (all 24 real-world Enoppy RWCO problems),
                    'cec' or 'cec2014' (IEEE CEC 2014 benchmark problems),
                    'quick' (fast Opfunu + Enoppy for quick tests),
                    'all' (panoramic continuous, shifted, and engineering).
        ndim: Dimension or sequence of dimensions for scalable continuous problems.
        selected_names: Explicit list of problem names to run.
    """
    suite_norm = suite_type.lower().replace("_", "-")
    if suite_norm not in _SUITE_CATEGORY:
        raise ValueError(
            f"Unknown suite_type: '{suite_type}'. Choose from 'standard', 'quick', 'opfunu', "
            f"'opfunu-all', 'shifted', 'enoppy', 'enoppy-all', 'cec', 'cec2014', 'cec14', 'all'."
        )
    ndims: list[int] = [ndim] if isinstance(ndim, int) else list(ndim)

    if selected_names is not None and len(selected_names) > 0:
        op_names, cec_names, en_names = _split_selected(
            suite_type, _SUITE_CATEGORY[suite_norm], selected_names
        )
        problems: list[Problem] = []
        for d in ndims:
            problems.extend(get_opfunu_problem(name, ndim=d) for name in op_names)
            problems.extend(get_cec_problem(name, ndim=d) for name in cec_names)
        problems.extend(get_enoppy_problem(name) for name in en_names)
        return problems

    if suite_norm == "opfunu":
        problems = []
        for d in ndims:
            problems.extend(get_opfunu_suite(selected_names=None, ndim=d))
        return problems

    if suite_norm in ("opfunu-all", "all-opfunu"):
        problems = []
        for d in ndims:
            for name in OPFUNU_SCALABLE:
                try:
                    problems.append(get_opfunu_problem(name, ndim=d))
                except ValueError:  # not defined in this dimension (LennardJones stops at 60-D)
                    continue
        return problems

    if suite_norm in ("shifted", "shifted-opfunu"):
        problems = []
        for d in ndims:
            problems.extend(get_shifted_opfunu_suite(ndim=d))
        return problems

    if suite_norm == "enoppy":
        return get_enoppy_suite(selected_names=None)

    if suite_norm in ("enoppy-all", "all-enoppy"):
        return get_all_enoppy_suite()

    if suite_norm in ("cec", "cec2014", "cec14"):
        cec_dims = [d for d in ndims if d in CEC_SUPPORTED_DIMS]
        if not cec_dims:
            raise ValueError(f"CEC2014 only supports ndim in {sorted(CEC_SUPPORTED_DIMS)}; got {ndims}.")
        problems = []
        for d in cec_dims:
            problems.extend(get_cec_suite(ndim=d))
        return problems

    if suite_norm == "quick":
        op_quick = []
        for d in ndims:
            op_quick.extend(get_opfunu_suite(["Ackley01", "ShiftedAckley"], ndim=d))
        en_quick = get_enoppy_suite(["WeldedBeam", "ThreeBarTruss"])
        return op_quick + en_quick

    if suite_norm in ("standard", "all"):
        op_names = ["Ackley01", "ShiftedAckley", "Alpine01", "ChungReynolds", "Griewank", "Zacharov"]
        if suite_norm == "all":
            op_names = list(OPFUNU_STANDARD_FUNCS.keys())
        problems = []
        for d in ndims:
            problems.extend(get_opfunu_suite(op_names, ndim=d))
        problems.extend(get_enoppy_suite())
        if suite_norm == "all":
            for d in ndims:
                problems.extend(get_shifted_opfunu_suite(ndim=d))
        return problems

    msg = f"Unhandled suite_type: '{suite_type}'."  # unreachable: validated above
    raise ValueError(msg)
