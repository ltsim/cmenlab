import math
import warnings
from typing import cast

import numpy as np
import pytest

from cmenlab.benchmarking.metrics import (
    FriedmanTestResult,
    ProblemAlgorithmStats,
    WilcoxonComparison,
    apply_holm_bonferroni,
    compute_friedman_posthoc,
    compute_friedman_ranks,
    compute_friedman_ranks_by_category,
    compute_friedman_ranks_by_ndim,
    compute_friedman_test,
    compute_friedman_test_by_ndim,
    compute_problem_stats,
    compute_wilcoxon_test,
)


def test_compute_problem_stats_with_dynamics() -> None:
    fits = [1.0, 2.0, 3.0, 4.0, 5.0]
    times = [0.1, 0.2, 0.15, 0.18, 0.12]
    divs = [[1.0, 0.5, 0.2], [0.9, 0.4, 0.1]]
    explores = [[100.0, 50.0, 10.0], [100.0, 40.0, 5.0]]
    exploits = [[0.0, 50.0, 90.0], [0.0, 60.0, 95.0]]
    stags = [3, 4]

    stats = compute_problem_stats(
        problem_name="TestProb",
        problem_category="Test",
        ndim=5,
        algorithm_name="GGWO",
        trials_fitness=fits,
        trials_time_s=times,
        trials_diversity=divs,
        trials_exploration=explores,
        trials_exploitation=exploits,
        trials_stagnation=stags,
    )
    assert stats.best == 1.0
    assert stats.worst == 5.0
    assert stats.mean == 3.0
    assert stats.median == 3.0
    assert stats.std == pytest.approx(1.58113883)
    assert stats.mean_time_s == pytest.approx(0.15)
    assert stats.mean_diversity > 0.0
    assert stats.final_diversity == pytest.approx(0.15)
    assert stats.stagnation_epochs in (3, 4)


def test_wilcoxon_extended_metrics() -> None:
    target = [0.1, 0.2, 0.15, 0.12, 0.18, 0.14, 0.16, 0.11]
    baseline = [10.0, 12.0, 11.5, 9.8, 10.5, 11.0, 12.2, 10.8]

    comp = compute_wilcoxon_test(
        target,
        baseline,
        alpha=0.05,
        problem_name="TestSphere",
        baseline_name="GWO",
    )
    assert isinstance(comp, WilcoxonComparison)
    assert comp.sign == "+"
    assert comp.p_value < 0.05
    assert comp.mean_diff > 0.0
    assert comp.improvement_pct > 90.0
    assert comp.effect_size_r > 0.0
    assert comp.baseline_algorithm == "GWO"

    # Reverse direction
    comp_worse = compute_wilcoxon_test(baseline, target, alpha=0.05)
    assert comp_worse.sign == "-"
    assert comp_worse.mean_diff < 0.0

    # Ties: shared values give a finite p-value; identical samples return 0.0
    comp_ties = compute_wilcoxon_test(
        [1.0, 1.0, 0.1, 0.2, 0.15, 0.12, 0.18, 0.14],
        [1.0, 1.0, 10.0, 12.0, 11.5, 9.8, 10.5, 11.0],
        alpha=0.05,
    )
    assert comp_ties.sign == "+"
    assert 0.0 < comp_ties.effect_size_r <= 1.0

    comp_same = compute_wilcoxon_test([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0])
    assert comp_same.sign == "="
    assert comp_same.effect_size_r == 0.0
    assert comp_same.z_score == 0.0


def test_friedman_ranks_empty_input() -> None:
    assert compute_friedman_ranks({}) == {}
    assert compute_friedman_ranks({"P1": {}}) == {}


def test_friedman_ranks() -> None:
    stats_p1 = {
        "A1": compute_problem_stats("P1", "C", 5, "A1", [1.0, 1.0], [0.1, 0.1]),
        "A2": compute_problem_stats("P1", "C", 5, "A2", [2.0, 2.0], [0.1, 0.1]),
        "A3": compute_problem_stats("P1", "C", 5, "A3", [3.0, 3.0], [0.1, 0.1]),
    }
    stats_p2 = {
        "A1": compute_problem_stats("P2", "C", 5, "A1", [1.0, 1.0], [0.1, 0.1]),
        "A2": compute_problem_stats("P2", "C", 5, "A2", [3.0, 3.0], [0.1, 0.1]),
        "A3": compute_problem_stats("P2", "C", 5, "A3", [2.0, 2.0], [0.1, 0.1]),
    }
    all_stats = {"P1": stats_p1, "P2": stats_p2}
    ranks = compute_friedman_ranks(all_stats)
    assert ranks["A1"] == 1.0
    assert ranks["A2"] == 2.5
    assert ranks["A3"] == 2.5


def test_tier_a_and_tier_b_metrics() -> None:
    stats = compute_problem_stats(
        problem_name="Sphere",
        problem_category="Opfunu",
        ndim=4,
        algorithm_name="GWOLN",
        trials_fitness=[1.0, 0.0, 0.0, 3.0],
        trials_time_s=[0.1, 0.1, 0.1, 0.1],
        trials_convergence=[
            [10.0, 5.0, 1.0],
            [10.0, 1e-9, 0.0],
            [8.0, 4.0, 0.0],
            [3.0],
        ],
        trials_nfe=[30, 30, 30, 30],
        f_global=0.0,
        x_global=np.zeros(4),
        trials_nfe_trajectories=[
            [10.0, 20.0, 30.0],
            [10.0, 20.0, 30.0],
            [10.0, 20.0, 30.0],
            [30.0],
        ],
        trials_std_fit=[[1.0, 0.2], [1.0, 0.4]],
        trials_solutions=[np.ones(4), np.zeros(4), np.zeros(4), np.full(4, 2.0)],
        trials_cv=[0.0, 0.0, 1e-7, 0.5],
        tol=1e-8,
    )
    assert stats.iqr == pytest.approx(1.5)
    assert stats.err_best == pytest.approx(0.0)
    assert stats.err_mean == pytest.approx(1.0)
    assert stats.err_median == pytest.approx(0.5)
    assert stats.err_std == pytest.approx(np.std([1.0, 0.0, 0.0, 3.0], ddof=1))
    assert stats.success_rate_pct == pytest.approx(50.0)
    assert 0.0 < stats.auc_norm < 1.0
    assert stats.nfe_to_target == pytest.approx(25.0)
    # Per-trial contribution: NFE at hit for successes (20, 30), total NFE for failures (30, 30).
    assert stats.ert == pytest.approx(55.0)
    assert stats.pop_std_final == pytest.approx(0.3)
    assert stats.x_err_mean == pytest.approx((1.0 + 0.0 + 0.0 + 2.0) / 4.0)
    assert stats.feas_rate_pct == pytest.approx(75.0)
    assert stats.mean_cv == pytest.approx((0.0 + 0.0 + 1e-7 + 0.5) / 4.0)
    assert stats.f_global == pytest.approx(0.0)
    assert stats.mean_nfe_trajectory == pytest.approx([15.0, 22.5, 30.0])


def test_ert_uses_nfe_at_hit_not_total_budget() -> None:
    stats = compute_problem_stats(
        problem_name="AllHit",
        problem_category="Opfunu",
        ndim=3,
        algorithm_name="GWO",
        trials_fitness=[0.0, 0.0, 0.0],
        trials_time_s=[0.1, 0.1, 0.1],
        trials_convergence=[[0.0], [0.0], [0.0]],
        trials_nfe=[100, 100, 100],
        f_global=0.0,
        trials_nfe_trajectories=[[10.0, 100.0], [10.0, 100.0], [10.0, 100.0]],
    )
    assert stats.nfe_to_target == pytest.approx(10.0)
    assert stats.ert == pytest.approx(10.0)


def test_tier_a_and_b_non_applicable_and_zero_success() -> None:
    stats_na = compute_problem_stats(
        problem_name="UnknownOpt",
        problem_category="Enoppy",
        ndim=3,
        algorithm_name="GWO",
        trials_fitness=[2.0, 4.0],
        trials_time_s=[0.1, 0.1],
    )
    assert math.isnan(stats_na.err_best)
    assert math.isnan(stats_na.success_rate_pct)
    assert math.isnan(stats_na.nfe_to_target)
    assert math.isnan(stats_na.ert)
    assert math.isnan(stats_na.x_err_mean)
    assert math.isnan(stats_na.feas_rate_pct)
    assert math.isnan(stats_na.mean_cv)
    assert math.isnan(stats_na.f_global)

    stats_fail = compute_problem_stats(
        problem_name="FailOpt",
        problem_category="Opfunu",
        ndim=3,
        algorithm_name="GWO",
        trials_fitness=[5.0, 6.0],
        trials_time_s=[0.1, 0.1],
        trials_convergence=[[5.0], [6.0]],
        trials_nfe=[50, 50],
        f_global=0.0,
        trials_nfe_trajectories=[[50.0], [50.0]],
    )
    assert stats_fail.auc_norm == pytest.approx(1.0)  # no progress toward the optimum is the worst area
    assert math.isnan(stats_fail.nfe_to_target)
    assert math.isinf(stats_fail.ert)


def test_friedman_omnibus_and_holm_bonferroni() -> None:
    # N < 2 or k < 3 returns None
    one_prob = {
        "P1": {
            "A1": compute_problem_stats("P1", "C", 5, "A1", [1.0], [0.1]),
            "A2": compute_problem_stats("P1", "C", 5, "A2", [2.0], [0.1]),
            "A3": compute_problem_stats("P1", "C", 5, "A3", [3.0], [0.1]),
        }
    }
    assert compute_friedman_test(one_prob) is None

    one_algo = {
        "P1": {"A1": compute_problem_stats("P1", "C", 5, "A1", [1.0], [0.1])},
        "P2": {"A1": compute_problem_stats("P2", "C", 5, "A1", [2.0], [0.1])},
    }
    assert compute_friedman_test(one_algo) is None

    two_algos = {
        "P1": {
            "A1": compute_problem_stats("P1", "C", 5, "A1", [1.0], [0.1]),
            "A2": compute_problem_stats("P1", "C", 5, "A2", [2.0], [0.1]),
        },
        "P2": {
            "A1": compute_problem_stats("P2", "C", 5, "A1", [1.0], [0.1]),
            "A2": compute_problem_stats("P2", "C", 5, "A2", [2.0], [0.1]),
        },
    }
    ft2 = compute_friedman_test(two_algos)
    assert isinstance(ft2, FriedmanTestResult)
    assert ft2.k_algorithms == 2
    assert ft2.n_problems == 2
    assert math.isnan(ft2.iman_davenport_ff)
    assert ft2.p_value_chi2 == ft2.p_value_ff
    assert 0.0 <= ft2.p_value_chi2 <= 1.0

    all_stats = {
        f"P{i}": {
            "A1": compute_problem_stats(f"P{i}", "C", 5, "A1", [1.0], [0.1]),
            "A2": compute_problem_stats(f"P{i}", "C", 5, "A2", [2.0], [0.1]),
            "A3": compute_problem_stats(f"P{i}", "C", 5, "A3", [3.0], [0.1]),
        }
        for i in range(5)
    }
    ft = compute_friedman_test(all_stats)
    assert isinstance(ft, FriedmanTestResult)
    assert ft.n_problems == 5
    assert ft.k_algorithms == 3
    assert ft.chi2_f == pytest.approx(10.0)
    assert ft.p_value_chi2 < 0.01
    assert ft.p_value_ff < 0.01

    wilcox = {
        "P1": {
            "REF": WilcoxonComparison("P1", "REF", "REF", sign="="),
            "B1": WilcoxonComparison("P1", "B1", "REF", mean_diff=1.0, p_value=0.01, sign="+"),
            "B2": WilcoxonComparison("P1", "B2", "REF", mean_diff=-1.0, p_value=0.04, sign="-"),
            "B3": WilcoxonComparison("P1", "B3", "REF", mean_diff=0.5, p_value=0.20, sign="="),
        }
    }
    apply_holm_bonferroni(wilcox, alpha=0.05)
    assert wilcox["P1"]["B1"].p_value_holm == pytest.approx(0.03)
    assert wilcox["P1"]["B1"].sign_holm == "+"
    assert wilcox["P1"]["B2"].p_value_holm == pytest.approx(0.08)
    assert wilcox["P1"]["B2"].sign_holm == "="
    assert wilcox["P1"]["B3"].p_value_holm == pytest.approx(0.20)
    assert wilcox["P1"]["B3"].sign_holm == "="


def test_friedman_by_category_and_posthoc() -> None:
    all_stats = {
        "P1": {
            "A1": compute_problem_stats("P1", "Unimodal", 5, "A1", [1.0], [0.1]),
            "A2": compute_problem_stats("P1", "Unimodal", 5, "A2", [2.0], [0.1]),
            "A3": compute_problem_stats("P1", "Unimodal", 5, "A3", [3.0], [0.1]),
        },
        "P2": {
            "A1": compute_problem_stats("P2", "Unimodal", 5, "A1", [1.0], [0.1]),
            "A2": compute_problem_stats("P2", "Unimodal", 5, "A2", [2.0], [0.1]),
            "A3": compute_problem_stats("P2", "Unimodal", 5, "A3", [3.0], [0.1]),
        },
        "P3": {
            "A1": compute_problem_stats("P3", "Multimodal", 5, "A1", [3.0], [0.1]),
            "A2": compute_problem_stats("P3", "Multimodal", 5, "A2", [1.0], [0.1]),
            "A3": compute_problem_stats("P3", "Multimodal", 5, "A3", [2.0], [0.1]),
        },
    }
    by_cat = compute_friedman_ranks_by_category(all_stats)
    assert set(by_cat.keys()) == {"Unimodal", "Multimodal"}
    assert by_cat["Unimodal"]["A1"] == pytest.approx(1.0)
    assert by_cat["Multimodal"]["A2"] == pytest.approx(1.0)

    # Edge cases: N < 2 or k < 3
    assert compute_friedman_posthoc({"P1": all_stats["P1"]}, "A1") == []
    assert compute_friedman_posthoc({}, "A1") == []

    posthoc = compute_friedman_posthoc(all_stats, "A1")
    assert len(posthoc) == 2
    assert {r["algorithm"] for r in posthoc} == {"A2", "A3"}
    assert all(0.0 <= cast("float", r["p_value"]) <= cast("float", r["p_value_holm"]) <= 1.0 for r in posthoc)


def test_friedman_ranks_rtol_zero_and_inf_ties() -> None:
    all_stats = {
        "LargeScale": {
            "A1": compute_problem_stats("LargeScale", "C", 5, "A1", [1e6], [0.1]),
            "A2": compute_problem_stats("LargeScale", "C", 5, "A2", [1e6 + 5.0], [0.1]),
            "A3": compute_problem_stats("LargeScale", "C", 5, "A3", [1e6 + 5.0 + 1e-13], [0.1]),
        },
        "InfTies": {
            "A1": compute_problem_stats("InfTies", "C", 5, "A1", [float("-inf")], [0.1]),
            "A2": compute_problem_stats("InfTies", "C", 5, "A2", [float("inf")], [0.1]),
            "A3": compute_problem_stats("InfTies", "C", 5, "A3", [float("inf")], [0.1]),
        },
    }
    ranks = compute_friedman_ranks(all_stats)
    # LargeScale: A1=1.0, A2 & A3 tied at 2.5; InfTies: A1=1.0, A2 & A3 tied at 2.5
    assert ranks["A1"] == pytest.approx(1.0)
    assert ranks["A2"] == pytest.approx(2.5)
    assert ranks["A3"] == pytest.approx(2.5)


def test_wilcoxon_sign_disagrees_with_mean_diff_and_inf_handling() -> None:
    # Target is lower in 7 of 8 runs, one outlier of 100.0 -> mean_diff < 0, but the ranks favor the target
    target = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0]
    baseline = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    comp = compute_wilcoxon_test(target, baseline, alpha=0.05)
    assert comp.mean_diff < 0.0
    assert comp.z_score > 0.0
    assert 0.0 < comp.effect_size_r <= 1.0
    if comp.p_value < 0.05:
        assert comp.sign == "+"

    # Clear rank-sum win with outlier reversing mean_diff
    target2 = [0.0] * 12 + [1000.0]
    baseline2 = [float(i + 1) for i in range(12)] + [0.0]
    comp2 = compute_wilcoxon_test(target2, baseline2, alpha=0.05)
    assert comp2.mean_diff < 0.0
    assert comp2.p_value < 0.05
    assert comp2.sign == "+"
    assert comp2.z_score > 0.0
    assert -1.0 <= comp2.effect_size_r <= 1.0

    # +/-inf handling: +inf becomes a sentinel above every finite value, without NaN
    t_inf = [float("inf"), 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    b_inf = [float("inf"), 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    comp_tie_inf = compute_wilcoxon_test(t_inf, b_inf, alpha=0.05)
    assert not math.isnan(comp_tie_inf.p_value)
    assert comp_tie_inf.p_value < 0.05
    assert comp_tie_inf.sign == "+"
    assert 0.5 < comp_tie_inf.effect_size_r < 1.0  # the target's own inf ranks above the baseline's 2.0

    t_one_inf = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    b_one_inf = [float("inf"), 2.0, 2.0, 2.0, 2.0, 2.0]
    comp_one_inf = compute_wilcoxon_test(t_one_inf, b_one_inf, alpha=0.05)
    assert not math.isnan(comp_one_inf.p_value)
    assert comp_one_inf.p_value < 0.05
    assert comp_one_inf.sign == "+"
    assert comp_one_inf.effect_size_r == pytest.approx(1.0)

    comp_all_inf = compute_wilcoxon_test([float("inf")] * 4, [float("inf")] * 4)
    assert comp_all_inf.p_value == 1.0
    assert comp_all_inf.sign == "="


def test_auc_norm_with_inf_no_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        stats = compute_problem_stats(
            problem_name="InfConv",
            problem_category="C",
            ndim=5,
            algorithm_name="GWO",
            trials_fitness=[1.0],
            trials_time_s=[0.1],
            trials_convergence=[[float("inf"), 2.0, 1.0]],
        )
    assert math.isnan(stats.auc_norm)


def test_apply_holm_bonferroni_grouped_by_ndim_and_uses_comp_sign() -> None:
    stats = {
        "P1_D10": {"A": compute_problem_stats("P1_D10", "C", 10, "A", [1.0], [0.1])},
        "P2_D10": {"A": compute_problem_stats("P2_D10", "C", 10, "A", [1.0], [0.1])},
        "P1_D30": {"A": compute_problem_stats("P1_D30", "C", 30, "A", [1.0], [0.1])},
    }
    wilcox = {
        "P1_D10": {
            "B1": WilcoxonComparison("P1_D10", "B1", "A", mean_diff=-5.0, p_value=0.02, sign="+"),
        },
        "P2_D10": {
            "B1": WilcoxonComparison("P2_D10", "B1", "A", mean_diff=1.0, p_value=0.04, sign="+"),
        },
        "P1_D30": {
            "B1": WilcoxonComparison("P1_D30", "B1", "A", mean_diff=1.0, p_value=0.03, sign="+"),
        },
    }
    apply_holm_bonferroni(wilcox, alpha=0.05, stats=stats)
    # ndim=10 family has m=2: 0.02*2=0.04 (<0.05 -> sign "+"), 0.04*1=0.04 (<0.05 -> sign "+")
    assert wilcox["P1_D10"]["B1"].p_value_holm == pytest.approx(0.04)
    assert wilcox["P1_D10"]["B1"].sign_holm == "+"  # follows comp.sign, not mean_diff
    assert wilcox["P2_D10"]["B1"].p_value_holm == pytest.approx(0.04)
    assert wilcox["P2_D10"]["B1"].sign_holm == "+"
    # ndim=30 family has m=1: 0.03*1=0.03
    assert wilcox["P1_D30"]["B1"].p_value_holm == pytest.approx(0.03)
    assert wilcox["P1_D30"]["B1"].sign_holm == "+"


def test_friedman_test_k2_identical_means() -> None:
    same_two = {
        "P1": {
            "A1": compute_problem_stats("P1", "C", 5, "A1", [1.0], [0.1]),
            "A2": compute_problem_stats("P1", "C", 5, "A2", [1.0], [0.1]),
        },
        "P2": {
            "A1": compute_problem_stats("P2", "C", 5, "A1", [2.0], [0.1]),
            "A2": compute_problem_stats("P2", "C", 5, "A2", [2.0], [0.1]),
        },
    }
    ft = compute_friedman_test(same_two)
    assert isinstance(ft, FriedmanTestResult)
    assert ft.k_algorithms == 2
    assert ft.p_value_chi2 == 1.0
    assert ft.p_value_ff == 1.0
    assert math.isnan(ft.iman_davenport_ff)


def test_friedman_ranks_and_test_by_ndim() -> None:
    all_stats = {
        "P1_D10": {
            "A": compute_problem_stats("P1_D10", "U", 10, "A", [1.0], [0.1]),
            "B": compute_problem_stats("P1_D10", "U", 10, "B", [2.0], [0.1]),
            "C": compute_problem_stats("P1_D10", "U", 10, "C", [3.0], [0.1]),
        },
        "P2_D10": {
            "A": compute_problem_stats("P2_D10", "U", 10, "A", [1.0], [0.1]),
            "B": compute_problem_stats("P2_D10", "U", 10, "B", [2.0], [0.1]),
            "C": compute_problem_stats("P2_D10", "U", 10, "C", [3.0], [0.1]),
        },
        "P1_D120": {
            "A": compute_problem_stats("P1_D120", "U", 120, "A", [3.0], [0.1]),
            "B": compute_problem_stats("P1_D120", "U", 120, "B", [1.0], [0.1]),
            "C": compute_problem_stats("P1_D120", "U", 120, "C", [2.0], [0.1]),
        },
        "P2_D120": {
            "A": compute_problem_stats("P2_D120", "U", 120, "A", [3.0], [0.1]),
            "B": compute_problem_stats("P2_D120", "U", 120, "B", [1.0], [0.1]),
            "C": compute_problem_stats("P2_D120", "U", 120, "C", [2.0], [0.1]),
        },
    }
    ranks_by_dim = compute_friedman_ranks_by_ndim(all_stats)
    assert list(ranks_by_dim.keys()) == [10, 120]
    assert ranks_by_dim[10]["A"] == pytest.approx(1.0)
    assert ranks_by_dim[120]["B"] == pytest.approx(1.0)

    tests_by_dim = compute_friedman_test_by_ndim(all_stats)
    assert set(tests_by_dim.keys()) == {10, 120}
    assert tests_by_dim[10] is not None
    assert tests_by_dim[10].n_problems == 2
    assert tests_by_dim[120] is not None
    assert tests_by_dim[120].n_problems == 2


def _cell(prob: str, algo: str, mean: float) -> ProblemAlgorithmStats:
    return ProblemAlgorithmStats(
        problem_name=prob,
        problem_category="math",
        ndim=2,
        algorithm_name=algo,
        n_trials=3,
        best=mean,
        worst=mean,
        mean=mean,
        median=mean,
        std=0.0,
        mean_time_s=0.0,
    )


def test_friedman_nan_mean_ranks_last_and_ties_with_nan() -> None:
    ranks = compute_friedman_ranks(
        {"p1": {"A": _cell("p1", "A", 1.0), "B": _cell("p1", "B", 2.0), "C": _cell("p1", "C", math.nan)}}
    )
    assert ranks == {"A": 1.0, "B": 2.0, "C": 3.0}
    tied = compute_friedman_ranks(
        {"p1": {"A": _cell("p1", "A", math.nan), "B": _cell("p1", "B", math.nan), "C": _cell("p1", "C", 5.0)}}
    )
    assert tied == {"A": 2.5, "B": 2.5, "C": 1.0}


def test_friedman_omnibus_uses_complete_cases_only() -> None:
    orders = {"p1": (1.0, 2.0, 3.0), "p2": (1.0, 2.0, 3.0), "p3": (3.0, 2.0, 1.0)}
    all_stats = {
        prob: {algo: _cell(prob, algo, val) for algo, val in zip("ABC", vals, strict=True)}
        for prob, vals in orders.items()
    }
    all_stats["p4"] = {
        "A": _cell("p4", "A", 1.0),
        "B": _cell("p4", "B", 2.0),
        "C": _cell("p4", "C", math.nan),
    }
    result = compute_friedman_test(all_stats)
    assert result is not None
    assert result.n_problems == 3  # p4 dropped: its C mean is NaN
    assert math.isfinite(result.chi2_f)
    assert compute_friedman_test_by_ndim(all_stats)[2] is not None
    assert compute_friedman_ranks_by_category(all_stats)["math"]["A"] == pytest.approx(
        1.5
    )  # p4 ranks A first


def test_auc_norm_ranks_a_stuck_run_below_an_improving_one() -> None:
    def auc(curves: list[list[float]], f_global: float | None) -> float:
        return compute_problem_stats(
            problem_name="P",
            problem_category="Opfunu",
            ndim=2,
            algorithm_name="A",
            trials_fitness=[c[-1] for c in curves],
            trials_time_s=[0.1] * len(curves),
            trials_convergence=curves,
            f_global=f_global,
        ).auc_norm

    stuck, improving = [[50.0] * 10], [[50.0, 1.0, 0.1] + [0.0] * 7]
    for f_global in (0.0, None):
        assert auc(stuck, f_global) == pytest.approx(1.0)
        assert auc(improving, f_global) < 0.1
    assert auc([[0.0] * 5], 0.0) == pytest.approx(0.0)  # started at the optimum


def test_wilcoxon_does_not_depend_on_trial_order() -> None:
    target = [float(v) for v in range(1, 11)]
    baseline = [v + 0.5 for v in target]
    forward = compute_wilcoxon_test(target, baseline)
    reverse = compute_wilcoxon_test(target, baseline[::-1])
    assert forward.p_value == pytest.approx(reverse.p_value)
    assert forward.sign == reverse.sign == "="


def test_nfe_to_target_counts_a_hit_in_the_initial_population() -> None:
    stats = compute_problem_stats(
        problem_name="P",
        problem_category="Opfunu",
        ndim=2,
        algorithm_name="A",
        trials_fitness=[0.0],
        trials_time_s=[0.1],
        trials_convergence=[[0.0, 0.0]],
        trials_nfe=[30],
        f_global=0.0,
        trials_nfe_trajectories=[[20.0, 30.0]],
        trials_init_best=[0.0],
        trials_init_nfe=[10.0],
    )
    assert stats.nfe_to_target == pytest.approx(10.0)
    assert stats.ert == pytest.approx(10.0)
