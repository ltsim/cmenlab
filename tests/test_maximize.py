"""Maximisation problems must rank, compare and summarise in the right direction."""

import math

import menzoo as mz
import numpy as np
import pytest

from cmenlab.benchmarking.metrics import (
    ProblemAlgorithmStats,
    compute_friedman_ranks,
    compute_friedman_test,
    compute_problem_stats,
    compute_wilcoxon_test,
)
from cmenlab.benchmarking.runner import BenchmarkRunner
from cmenlab.problems.base import Problem

ALGOS = {"GWO": mz.get_optimizer("GreyWolfOptimizer"), "GA": mz.get_optimizer("GA")}


def _cell(algo: str, fitness: list[float], *, maximize: bool) -> ProblemAlgorithmStats:
    return compute_problem_stats(
        "p",
        "Custom",
        2,
        algo,
        fitness,
        [0.0] * len(fitness),
        trials_convergence=[[value - 5.0, value] for value in fitness] if maximize else None,
        maximize=maximize,
    )


def test_best_worst_auc_and_ranks_follow_the_sense() -> None:
    high = _cell("high", [9.0, 10.0], maximize=True)
    low = _cell("low", [1.0, 2.0], maximize=True)
    assert (high.best, high.worst) == (10.0, 9.0)
    assert 0.0 <= high.auc_norm <= 1.0
    assert compute_friedman_ranks({"p": {"high": high, "low": low}}) == {"high": 1.0, "low": 2.0}


def test_wilcoxon_sign_follows_the_sense() -> None:
    high = [10.0 + i for i in range(8)]
    low = [1.0 + i * 0.5 for i in range(8)]
    comp = compute_wilcoxon_test(high, low, maximize=True)
    assert comp.sign == "+"
    assert comp.mean_diff > 0
    assert comp.target_mean == pytest.approx(13.5)
    assert compute_wilcoxon_test(high, low).sign == "-"


def test_no_win_is_claimed_below_three_runs() -> None:
    assert compute_wilcoxon_test([1.0, 1.0], [5.0, 5.0]).sign == "="


def test_friedman_test_on_a_mixed_suite_matches_the_all_minimisation_one() -> None:
    values = {"A": 1.0, "B": 2.0, "C": 3.0}
    all_min = {
        f"p{i}": {a: _cell(a, [v + i] * 2, maximize=False) for a, v in values.items()} for i in range(4)
    }
    mixed = {
        f"p{i}": {
            a: _cell(a, [(-v if i % 2 else v) + i] * 2, maximize=bool(i % 2)) for a, v in values.items()
        }
        for i in range(4)
    }
    expected, got = compute_friedman_test(all_min), compute_friedman_test(mixed)
    assert expected is not None
    assert got is not None
    assert not math.isnan(got.chi2_f)
    assert got.chi2_f == pytest.approx(expected.chi2_f)


def test_runner_passes_the_sense_to_statistics_and_wilcoxon() -> None:
    problem = Problem(
        name="inverted_sphere",
        fn=lambda x: -float(np.sum(np.asarray(x) ** 2)),
        low=[-5.0] * 3,
        up=[5.0] * 3,
        sense="max",
    )
    res = BenchmarkRunner(algorithms=ALGOS, epoch=20, pop_size=15, n_trials=7).run(
        [problem], verbose=False
    )
    cells = res.stats["inverted_sphere"]
    assert all(st.maximize and st.best >= st.worst for st in cells.values())
    winner = max(cells, key=lambda a: cells[a].mean)
    assert min(res.friedman_ranks, key=lambda a: res.friedman_ranks[a]) == winner
    comp = res.wilcoxon_results["inverted_sphere"]["GA"]
    assert (comp.mean_diff > 0) == (winner == "GWO")
