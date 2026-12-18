import menzoo as mz
import numpy as np
import pytest

from cmenlab.benchmarking.evaluator import Evaluator
from cmenlab.benchmarking.runner import BenchmarkRunner
from cmenlab.benchmarking.trial import run_trial
from cmenlab.problems.base import Problem
from cmenlab.problems.registry import load_problem_suite

ALGOS = {
    "PSO": mz.get_optimizer("PSO"),
    "GA": mz.get_optimizer("GA"),
    "GWO": mz.get_optimizer("GreyWolfOptimizer"),
}


def _mixed_box() -> Problem:
    """Disjoint ranges per dimension: sampling with the first dimension's bounds would leave the box."""
    return Problem(
        name="Mixed", fn=lambda x: float(np.sum(x**2)), low=[-1.0, 10.0, 100.0], up=[1.0, 20.0, 200.0]
    )


@pytest.mark.parametrize("name", ["PSO", "GA", "GWO"])
def test_collection_respects_per_dimension_bounds_and_improves(name: str) -> None:
    problem = _mixed_box()
    trial = run_trial(ALGOS[name], problem, 30, 15, seed=42, save_populations=True)
    trace = trial["population_trace"]
    assert trace is not None
    positions = np.asarray(trace["positions"])
    assert np.all(positions >= problem.low - 1e-5)
    assert np.all(positions <= problem.up + 1e-5)
    assert trial["convergence"][-1] <= trial["convergence"][0]
    assert trial["best_fitness"] < 10_300.0  # the optimum is 10 100, a random point averages about 28 000


@pytest.mark.parametrize("name", ["PSO", "GA", "GWO"])
def test_seed_reproduces_the_trial(name: str) -> None:
    first, again, other = (
        run_trial(ALGOS[name], _mixed_box(), 10, 10, seed=seed) for seed in (1, 1, 2)
    )
    assert first["convergence"] == again["convergence"]
    assert first["convergence"] != other["convergence"]


@pytest.mark.parametrize("max_fe", [10, 37, 100])
def test_budget_is_spent_exactly(max_fe: int) -> None:
    seen: list[int] = []

    def counted(x: np.ndarray) -> float:
        seen.append(1)
        return float(x @ x)

    problem = Problem(name="Counted", fn=counted, low=[-1.0] * 3, up=[1.0] * 3)
    trial = run_trial(ALGOS["GWO"], problem, 100, 10, seed=0, termination={"max_fe": max_fe})
    assert (trial["nfe"], len(seen), trial["stop_reason"]) == (max_fe, max_fe, "fe")


def test_init_best_is_the_best_of_the_initial_population() -> None:
    scored: list[float] = []

    def recorded(x: np.ndarray) -> float:
        scored.append(float(x @ x))
        return scored[-1]

    problem = Problem(name="Recorded", fn=recorded, low=[-1.0] * 3, up=[1.0] * 3)
    trial = run_trial(ALGOS["GWO"], problem, 5, 10, seed=0)
    assert trial["init_best"] == min(scored[:10])
    assert trial["best_fitness"] <= trial["init_best"]


def test_budget_spent_by_initialization_still_records_one_point() -> None:
    trial = run_trial(ALGOS["PSO"], _mixed_box(), 1, 10, seed=0, termination={"max_fe": 10})
    assert (trial["nfe"], trial["convergence"]) == (10, [trial["best_fitness"]])


def test_evaluator_minimises_by_negation_and_scores_nan_as_worst() -> None:
    problem = Problem(
        name="Up", fn=lambda x: np.nan if x[0] > 8 else float(x[0]), low=[0.0], up=[9.0], sense="max"
    )
    assert Evaluator(problem)(np.array([[1.0], [3.0], [9.0]])).tolist() == [-1.0, -3.0, np.inf]


def test_maximisation_reports_the_best_in_the_problem_sense() -> None:
    problem = Problem(name="Up", fn=lambda x: float(x[0]), low=[0.0], up=[9.0], sense="max")
    trial = run_trial(ALGOS["GWO"], problem, 20, 10, seed=0)
    assert trial["best_fitness"] == pytest.approx(9.0, abs=1e-3)
    assert trial["convergence"] == sorted(trial["convergence"])


def test_nan_objective_values_never_become_the_best() -> None:
    problem = Problem(name="HalfNaN", fn=lambda x: np.nan if x[0] > 0 else x[0], low=[-1.0], up=[1.0])
    trial = run_trial(ALGOS["PSO"], problem, 10, 10, seed=3)
    assert np.isfinite(trial["best_fitness"])


def test_runner_cec14_and_enoppy_end_to_end() -> None:
    problems = load_problem_suite(
        suite_type="cec2014",
        ndim=10,
        selected_names=["CEC14_F1", "CEC14_F4", "CEC14_F17"],
    ) + load_problem_suite(suite_type="enoppy", selected_names=["WeldedBeam"])
    algos = {"GWO": ALGOS["GWO"], "GA": ALGOS["GA"], "PSO": ALGOS["PSO"]}
    runner_obj = BenchmarkRunner(
        algorithms=algos, epoch=5, pop_size=10, n_trials=1, n_jobs=1, seed_base=42, exact_nfe=True
    )
    res = runner_obj.run(problems, verbose=False, suite="cec2014+enoppy")
    for prob in problems:
        for algo in algos:
            st = res.stats[prob.name][algo]
            assert st.mean_nfe == 60.0  # initial population + 5 epochs of 10
            assert np.isfinite(st.best)
            assert np.isfinite(st.mean)


def test_stop_max_epoch_reason_on_trivial_function() -> None:
    prob = Problem(name="Sphere3", fn=lambda x: float(np.sum(x**2)), low=[-5.0] * 3, up=[5.0] * 3)
    gwo = ALGOS["GWO"]
    trial = run_trial(gwo, prob, 8, 10, seed=1, termination={"max_epoch": 4})
    assert (trial["stop_reason"], len(trial["convergence"])) == ("epoch", 4)
    trial_free = run_trial(gwo, prob, 4, 10, seed=1)
    assert trial_free["stop_reason"] == "epoch"
    assert trial_free["best_fitness"] >= 0.0
