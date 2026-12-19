from typing import Any, cast

import menzoo as mz
import numpy as np
import opfunu.name_based as ob
import pytest
from enoppy.paper_based import rwco_2020 as rwco

import cmenlab as cml
from cmenlab.problems.base import Problem
from cmenlab.problems.enoppy_suite import (
    get_all_enoppy_suite,
    get_enoppy_problem,
)
from cmenlab.problems.opfunu_suite import (
    ALL_OPFUNU_FUNCS,
    OPFUNU_STANDARD_FUNCS,
    OPFUNU_STOCHASTIC_FUNCS,
    get_opfunu_problem,
    get_shifted_opfunu_problem,
    get_shifted_opfunu_suite,
)
from cmenlab.problems.registry import load_problem_suite


def float_of(problem: Problem, x: np.ndarray) -> float:
    """Objective value of a single solution."""
    return float(problem.evaluate(np.atleast_2d(x))[0])


def test_benchmark_problem_wrapper() -> None:
    def simple_func(x: np.ndarray) -> Any:
        return np.sum(x**2)

    prob = Problem(
        name="TestSphere",
        fn=simple_func,
        low=[-5.0] * 3,
        up=[5.0] * 3,
        category="Test",
    )
    sol = np.array([1.0, 2.0, 3.0])
    fitness = float_of(prob, sol)
    assert fitness == pytest.approx(14.0)


def test_opfunu_problem() -> None:
    prob = get_opfunu_problem("Ackley01", ndim=5)
    assert prob.n_dims == 5
    assert prob.category == "Opfunu"
    sol = np.zeros(5)
    val = float_of(prob, sol)
    assert isinstance(val, float)
    assert val < 1e-10


def test_enoppy_problem() -> None:
    prob = get_enoppy_problem("WeldedBeam")
    assert prob.n_dims == 4
    assert prob.category == "Enoppy-Mechanical"
    violation = prob.violation
    assert violation is not None
    sol = np.array([0.244369, 6.21752, 8.2915, 0.244369])
    val = float_of(prob, sol)
    assert isinstance(val, float)
    assert val > 0.0
    assert violation(sol) >= 0.0
    infeasible = np.array([0.1, 0.1, 0.1, 0.1])
    assert violation(infeasible) > 0.0


def test_all_enoppy_problems_evaluate() -> None:
    """All 24 RWCO problems must instantiate and evaluate a feasible-shaped x.

    Regression guard for three upstream Enoppy shape bugs: PGTDOP unpacking
    ``x[:6]`` into seven names, RobotGripper declaring ``_n_dims = 7`` with
    five bounds, and the nested equality-constraint arrays in RobotGripper/SCPP.
    """
    problems = get_all_enoppy_suite()
    assert len(problems) == 24
    for prob in problems:
        x = np.array([(lo + hi) / 2.0 for lo, hi in zip(prob.low, prob.up, strict=True)])
        value = float_of(prob, x)
        assert np.isfinite(float(np.asarray(value).ravel()[0])), prob.name


def test_load_problem_suite_quick() -> None:
    suite = load_problem_suite("quick", ndim=5)
    assert len(suite) == 4
    categories = {p.category for p in suite}
    assert "Opfunu" in categories
    assert "Enoppy-Mechanical" in categories


def test_shifted_ackley_problem() -> None:
    prob = get_opfunu_problem("ShiftedAckley", ndim=10)
    assert prob.n_dims == 10
    assert prob.category == "Opfunu"
    # Origin evaluation should be non-zero (testing zero-bias resistance)
    val_origin = float_of(prob, np.zeros(10))
    assert val_origin > 15.0
    # True shifted optimum should be zero
    assert prob.x_global is not None
    assert prob.x_global is not None
    val_opt = float_of(prob, prob.x_global)
    assert val_opt < 1e-10


def test_universal_shifted_opfunu_problem() -> None:
    prob = get_shifted_opfunu_problem("Griewank", ndim=10, shift_ratio=0.4)
    assert prob.n_dims == 10
    assert prob.category == "ShiftedOpfunu"
    # At origin, Griewank should not be 0.0 because of the shift
    val_origin = float_of(prob, np.zeros(10))
    assert val_origin > 0.05
    # At x = x_global (shifted optimum), value should be 0.0
    assert prob.x_global is not None
    val_opt = float_of(prob, prob.x_global)
    assert val_opt < 1e-10

    # Test full suite generation
    suite = get_shifted_opfunu_suite(ndim=5)
    assert len(suite) >= 10


def test_load_problem_suite_multiple_dimensions() -> None:
    suite = load_problem_suite("opfunu", ndim=[10, 20, 50], selected_names=["Ackley01", "ShiftedAckley"])
    assert len(suite) == 6
    dims = [p.n_dims for p in suite]
    assert dims == [10, 10, 20, 20, 50, 50]


def test_load_problem_suite_rejects_invalid_suite_even_with_selection() -> None:
    with pytest.raises(ValueError, match="Unknown suite_type"):
        load_problem_suite("bogus", ndim=10, selected_names=["Ackley01"])


def test_load_problem_suite_category_filter_rejects_foreign_names() -> None:
    with pytest.raises(ValueError, match="CEC14_F1"):
        load_problem_suite("opfunu", ndim=10, selected_names=["CEC14_F1"])
    with pytest.raises(ValueError, match="Ackley01"):
        load_problem_suite("enoppy", ndim=10, selected_names=["Ackley01"])
    with pytest.raises(ValueError, match="Ackley01"):
        load_problem_suite("cec14", ndim=10, selected_names=["Ackley01"])


def test_load_problem_suite_unknown_suite_message_lists_cec_aliases() -> None:
    with pytest.raises(ValueError, match="cec14") as exc:
        load_problem_suite("nope", ndim=10)
    assert "'cec'" in str(exc.value)


def test_load_problem_suite_mixed_selection() -> None:
    suite = load_problem_suite(
        ndim=[10, 30],
        selected_names=["Ackley01", "WeldedBeam"],
    )
    # 2 opfunu (10D, 30D) + 1 enoppy (4D)
    assert len(suite) == 3
    dims = sorted(p.n_dims for p in suite)
    assert dims == [4, 10, 30]


def test_load_problem_suite_extended_suites() -> None:
    # Shifted suite
    shifted_suite = load_problem_suite("shifted", ndim=10)
    assert len(shifted_suite) >= 10
    assert any("Shifted" in p.name for p in shifted_suite)

    # CEC 2014 suite
    cec_suite = load_problem_suite("cec2014", ndim=10)
    assert len(cec_suite) >= 8
    assert any("CEC14" in p.name for p in cec_suite)

    # Scalable Opfunu suite
    opfunu_all = load_problem_suite("opfunu-all", ndim=10)
    assert len(opfunu_all) == 37

    # Enoppy all suite
    enoppy_all = load_problem_suite("enoppy-all")
    assert len(enoppy_all) >= 20


def test_stochastic_opfunu_excluded_from_standard() -> None:
    for name in ("XinSheYang01", "Quartic"):
        assert name in OPFUNU_STOCHASTIC_FUNCS
        assert name in ALL_OPFUNU_FUNCS
        assert name not in OPFUNU_STANDARD_FUNCS

        prob = get_opfunu_problem(name, ndim=5)
        assert prob.n_dims == 5
        assert np.isfinite(float_of(prob, np.zeros(5)))

    standard_names = {p.name for p in load_problem_suite("opfunu", ndim=5)}
    assert not any("XinSheYang01" in n or "Quartic" in n for n in standard_names)


def test_all_enoppy_violation_funcs_safe() -> None:
    problems = get_all_enoppy_suite()
    for prob in problems:
        violation = prob.violation
        assert violation is not None
        x = np.array([(lo + hi) / 2.0 for lo, hi in zip(prob.low, prob.up, strict=True)])
        v = violation(x)
        assert isinstance(v, float), prob.name
        assert np.isfinite(v), prob.name

    # Specific regression checks: PGTDOP amend_position + HENDC1P log(x[8] - x[6] + 1e-8) NaN
    pgtdop = get_enoppy_problem("PGTDOP")
    x_pgt = np.array([(lo + hi) / 2.0 for lo, hi in zip(pgtdop.low, pgtdop.up, strict=True)])
    violation = pgtdop.violation
    assert violation is not None
    v_pgt = violation(x_pgt)
    assert isinstance(v_pgt, float)
    assert np.isfinite(v_pgt)

    hendc1p = get_enoppy_problem("HENDC1P")
    x_hend = np.array([(lo + hi) / 2.0 for lo, hi in zip(hendc1p.low, hendc1p.up, strict=True)])
    x_hend[8] = hendc1p.low[8]
    x_hend[6] = hendc1p.up[6]  # force x[8] < x[6] -> negative log argument
    violation = hendc1p.violation
    assert violation is not None
    v_hend = violation(x_hend)
    assert isinstance(v_hend, float)
    assert np.isfinite(v_hend)
    assert v_hend > 0.0


def test_problem_keeps_per_dimension_bounds() -> None:
    prob = Problem(name="B", fn=lambda x: float(x @ x), low=[-1.0, -2.0], up=[1.0, 2.0])
    assert (prob.n_dims, prob.low.tolist(), prob.up.tolist()) == (2, [-1.0, -2.0], [1.0, 2.0])
    assert (prob.category, prob.sense, prob.f_global) == ("Custom", "min", None)


@pytest.mark.parametrize(
    ("low", "up", "sense"),
    [([0.0], [1.0, 2.0], "min"), ([2.0], [1.0], "min"), ([], [], "min"), ([0.0], [1.0], "largest")],
)
def test_problem_rejects_invalid_definitions(low: list[float], up: list[float], sense: str) -> None:
    with pytest.raises(ValueError, match=r"low and up|sense"):
        Problem(name="bad", fn=lambda _x: 0.0, low=low, up=up, sense=sense)


def test_vectorized_suite_functions_match_their_scalar_evaluate() -> None:
    """opfunu's batch kernels are private API: every vectorized problem must agree with ``evaluate``."""
    rng = np.random.default_rng(0)
    vectorized = [p for p in load_problem_suite("opfunu-all", ndim=10) if p.vectorized]
    assert len(vectorized) > 30  # stochastic functions stay row by row
    for prob in vectorized:
        block = rng.uniform(prob.low, prob.up, (4, prob.n_dims))
        fn_self: Any = cast("Any", prob.fn).__self__
        scalar = fn_self.evaluate  # the opfunu instance
        np.testing.assert_allclose(prob.evaluate(block), [scalar(row) for row in block], equal_nan=True)


def test_problem_accepts_raw_opfunu_and_enoppy_objects() -> None:
    ack = cml.problem(ob.Ackley01(ndim=4))
    assert (ack.name, ack.n_dims, ack.category, ack.f_global) == (
        "Opfunu_Ackley01_4D",
        4,
        "Opfunu",
        0.0,
    )

    beam = cml.problem(rwco.WeldedBeamDesignProblem())
    assert (beam.name, beam.n_dims, beam.category) == (
        "Enoppy_WeldedBeamDesignProblem_4D",
        4,
        "Enoppy-Mechanical",
    )
    assert beam.violation is not None

    pgt = cml.problem(
        rwco.PlanetaryGearTrainDesignOptimizationProblem()
    )  # upstream x[:6] bug is repaired too
    assert np.isfinite(float_of(pgt, pgt.low + 1.0))

    assert cml.problem(ack) is ack  # a Problem passes through
    with pytest.raises(TypeError, match="cannot build"):
        cml.problem(object())


def test_benchmark_declaration_accepts_raw_objects() -> None:
    cf = cml.config(problems=(ob.Ackley01(ndim=3),), epoch=5, population=10, trials=1)
    prof = cml.profile(algorithms={"PSO": mz.get_optimizer("PSO")}, config=cf, name="Raw")
    res = cml.create(prof).execute(njobs=1)
    assert list(res.stats) == ["Opfunu_Ackley01_3D"]


def test_an_optimum_that_does_not_check_out_is_dropped() -> None:
    eggholder = get_opfunu_problem("EggHolder", ndim=10)  # opfunu declares the 2-D optimum for every D
    assert eggholder.f_global is None
    assert eggholder.x_global is None
    assert get_opfunu_problem("Ackley01", ndim=10).f_global == 0.0


def test_a_fixed_dimension_function_rejects_another_dimension() -> None:
    with pytest.raises(ValueError, match="only exists in 2-D"):
        get_opfunu_problem("Damavandi", ndim=10)
    assert get_opfunu_problem("Damavandi", ndim=2).n_dims == 2


def test_scalable_suite_skips_a_function_missing_in_a_dimension() -> None:
    names = [p.name for p in load_problem_suite("opfunu-all", ndim=80)]
    assert "Opfunu_LennardJones_80D" not in names
    assert not any("LennardJones" in n for n in names)
    assert len(names) == len(set(names)) == 36


def test_shifted_opfunu_multi_shift_suite() -> None:
    suite = get_shifted_opfunu_suite(selected_names=["Sphere"], ndim=10, n_shifts=10, shift_seed=42)
    suite_repeat = get_shifted_opfunu_suite(selected_names=["Sphere"], ndim=10, n_shifts=10, shift_seed=42)
    assert len(suite) == 10
    assert [p.name for p in suite] == [f"Shifted_Opfunu_Sphere_10D_s{i:02d}" for i in range(10)]

    optima = []
    for p1, p2 in zip(suite, suite_repeat, strict=True):
        assert p1.x_global is not None
        assert p2.x_global is not None
        assert p1.f_global is not None
        assert np.array_equal(p1.x_global, p2.x_global)
        assert np.all(p1.low < p1.x_global)
        assert np.all(p1.x_global < p1.up)
        assert float_of(p1, p1.x_global) == pytest.approx(p1.f_global, abs=1e-10)
        optima.append(tuple(p1.x_global.tolist()))
    assert len(set(optima)) == 10

    single = get_shifted_opfunu_suite(selected_names=["Sphere"], ndim=10, n_shifts=1)
    assert len(single) == 1
    assert single[0].name == "Shifted_Opfunu_Sphere_10D"

    for name in ("Rosenbrock", "Zacharov"):
        prob = get_shifted_opfunu_problem(name, ndim=10, shift_seed=7)
        assert prob.x_global is not None
        assert prob.f_global is not None
        assert np.all(prob.low < prob.x_global)
        assert np.all(prob.x_global < prob.up)
        assert float_of(prob, prob.x_global) == pytest.approx(prob.f_global, abs=1e-10)


@pytest.mark.parametrize("n_shifts", [0, -1])
def test_shifted_opfunu_suite_rejects_invalid_n_shifts(n_shifts: int) -> None:
    with pytest.raises(ValueError, match="n_shifts"):
        get_shifted_opfunu_suite(selected_names=["Sphere"], n_shifts=n_shifts)
