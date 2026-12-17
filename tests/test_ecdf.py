import math

import numpy as np
import pytest

import cmenlab as cml
from cmenlab.benchmarking.metrics import compute_problem_stats
from cmenlab.benchmarking.runner import BenchmarkResult
from cmenlab.measures.base import MetricContext, TrialRecord
from cmenlab.measures.cost import DEFAULT_ECDF_TARGETS, ECDF_AUC, ecdf_curve


def test_default_ecdf_targets_shape_and_range() -> None:
    assert len(DEFAULT_ECDF_TARGETS) == 51
    assert DEFAULT_ECDF_TARGETS[0] == pytest.approx(100.0)
    assert DEFAULT_ECDF_TARGETS[-1] == pytest.approx(1e-8)
    assert np.all(np.diff(DEFAULT_ECDF_TARGETS) < 0)


def test_ecdf_curve_monotonic_and_bounded() -> None:
    trials = [
        TrialRecord(fitness=0.0, nfe=30, convergence=[50.0, 1.0, 0.0], nfe_trajectory=[10.0, 20.0, 30.0]),
        TrialRecord(fitness=5.0, nfe=30, convergence=[200.0, 5.0, 5.0], nfe_trajectory=[10.0, 20.0, 30.0]),
    ]
    ctx = MetricContext(f_global=0.0)
    curve = ecdf_curve(trials, ctx, targets=[100.0, 10.0, 0.5])
    assert curve is not None
    grid, ecdf = curve
    assert np.allclose(grid, [10.0, 20.0, 30.0])
    # (trial, target) hits: t0 -> [10, 20, 30], t1 -> [20, 20, inf]
    assert np.allclose(ecdf, [1.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0])
    assert np.all(np.diff(ecdf) >= 0.0)
    assert np.all((ecdf >= 0.0) & (ecdf <= 1.0))


def test_ecdf_curve_returns_none_for_invalid_inputs() -> None:
    trials = [TrialRecord(fitness=0.0, nfe=10, convergence=[0.0], nfe_trajectory=[10.0])]
    assert ecdf_curve(trials, MetricContext(f_global=None)) is None
    assert ecdf_curve(trials, MetricContext(f_global=math.nan)) is None
    assert ecdf_curve(trials, MetricContext(f_global=math.inf)) is None
    assert ecdf_curve([], MetricContext(f_global=0.0)) is None
    assert ECDF_AUC.compute(trials, MetricContext(f_global=math.nan)) == {}


def test_ecdf_initial_population_hit() -> None:
    trials = [
        TrialRecord(
            fitness=0.0,
            nfe=30,
            convergence=[0.0, 0.0],
            nfe_trajectory=[20.0, 30.0],
            init=(0.0, 10.0),
        )
    ]
    ctx = MetricContext(f_global=0.0)
    curve = ecdf_curve(trials, ctx)
    assert curve is not None
    grid, ecdf = curve
    assert grid[0] == pytest.approx(10.0)
    assert np.allclose(ecdf, 1.0)
    assert ECDF_AUC.compute(trials, ctx)["ecdf_auc"] == pytest.approx(1.0)

    # Also verify via ProblemAlgorithmStats -> ecdf_frame
    st = compute_problem_stats(
        problem_name="P",
        problem_category="Opfunu",
        ndim=2,
        algorithm_name="A",
        trials_fitness=[0.0],
        trials_time_s=[0.1],
        trials_convergence=[[5.0, 5.0]],
        trials_nfe=[30],
        f_global=0.0,
        trials_nfe_trajectories=[[20.0, 30.0]],
        trials_init_best=[0.0],
        trials_init_nfe=[10.0],
    )
    assert st.ecdf_auc == pytest.approx(1.0)
    res = BenchmarkResult(
        stats={"P": {"A": st}},
        wilcoxon_results={},
        friedman_ranks={"A": 1.0},
        config={"pop_size": 10},
    )
    df = res.ecdf(targets=[10.0, 1.0])
    assert df["nfe"].iloc[0] == pytest.approx(10.0)
    assert np.allclose(df["ecdf"], 1.0)


def test_ecdf_maximize_orientation() -> None:
    improving = [
        TrialRecord(fitness=10.0, nfe=30, convergence=[0.0, 8.0, 10.0], nfe_trajectory=[10.0, 20.0, 30.0])
    ]
    overshoot = [TrialRecord(fitness=12.0, nfe=30, convergence=[12.0, 12.0], nfe_trajectory=[10.0, 30.0])]
    stuck = [
        TrialRecord(fitness=0.0, nfe=30, convergence=[0.0, 0.0, 0.0], nfe_trajectory=[10.0, 20.0, 30.0])
    ]
    ctx = MetricContext(f_global=10.0, maximize=True)

    auc_imp = ECDF_AUC.compute(improving, ctx)["ecdf_auc"]
    auc_over = ECDF_AUC.compute(overshoot, ctx)["ecdf_auc"]
    auc_stuck = ECDF_AUC.compute(stuck, ctx)["ecdf_auc"]
    assert 0.0 < auc_imp < 1.0
    assert auc_over == pytest.approx(1.0)
    assert auc_stuck < auc_imp

    st = compute_problem_stats(
        problem_name="MaxP",
        problem_category="Custom",
        ndim=2,
        algorithm_name="A",
        trials_fitness=[10.0],
        trials_time_s=[0.1],
        trials_convergence=[[0.0, 8.0, 10.0]],
        trials_nfe=[30],
        f_global=10.0,
        trials_nfe_trajectories=[[10.0, 20.0, 30.0]],
        maximize=True,
    )
    assert st.ecdf_auc == pytest.approx(auc_imp)


def test_ecdf_auc_bounds_and_degenerate_grids() -> None:
    ctx = MetricContext(f_global=0.0)
    # Single NFE point (span == 0)
    single = [TrialRecord(fitness=0.0, nfe=10)]
    assert ECDF_AUC.compute(single, ctx)["ecdf_auc"] == pytest.approx(1.0)
    # Zero NFE fallback
    zero_nfe = [TrialRecord(fitness=1e6, nfe=0)]
    assert ECDF_AUC.compute(zero_nfe, ctx)["ecdf_auc"] == pytest.approx(0.0)
    # Linear fallback when nfe_grid starts at 0
    curve = ecdf_curve(
        [TrialRecord(fitness=0.0, nfe=20, convergence=[1.0, 0.0], nfe_trajectory=[10.0, 20.0])],
        ctx,
        nfe_grid=[0.0, 10.0, 20.0],
    )
    assert curve is not None
    assert np.all((curve[1] >= 0.0) & (curve[1] <= 1.0))


def test_ecdf_frame_and_result_method() -> None:
    p1_fast = compute_problem_stats(
        "P1",
        "math",
        2,
        "Fast",
        [0.0],
        [0.1],
        trials_convergence=[[1.0, 0.0]],
        trials_nfe=[20],
        f_global=0.0,
        trials_nfe_trajectories=[[10.0, 20.0]],
    )
    p1_slow = compute_problem_stats(
        "P1",
        "math",
        2,
        "Slow",
        [50.0],
        [0.1],
        trials_convergence=[[200.0, 50.0]],
        trials_nfe=[20],
        f_global=0.0,
        trials_nfe_trajectories=[[10.0, 20.0]],
    )
    p2_fast = compute_problem_stats(
        "P2",
        "math",
        2,
        "Fast",
        [0.0],
        [0.1],
        trials_convergence=[[10.0, 1.0, 0.0]],
        trials_nfe=[30],
        f_global=0.0,
        trials_nfe_trajectories=[[10.0, 20.0, 30.0]],
    )
    p2_slow = compute_problem_stats(
        "P2",
        "math",
        2,
        "Slow",
        [500.0],
        [0.1],
        trials_convergence=[[500.0, 500.0, 500.0]],
        trials_nfe=[30],
        f_global=0.0,
        trials_nfe_trajectories=[[10.0, 20.0, 30.0]],
    )
    p_nan = compute_problem_stats(
        "P_nan",
        "eng",
        2,
        "Fast",
        [0.0],
        [0.1],
        trials_convergence=[[0.0, 0.0]],
        trials_nfe=[100],
        f_global=math.nan,
        trials_nfe_trajectories=[[50.0, 100.0]],
    )
    res = BenchmarkResult(
        stats={
            "P1": {"Fast": p1_fast, "Slow": p1_slow},
            "P2": {"Fast": p2_fast, "Slow": p2_slow},
            "P_nan": {"Fast": p_nan},
        },
        wilcoxon_results={},
        friedman_ranks={"Fast": 1.0, "Slow": 2.0},
    )

    df_agg = cml.ecdf_frame(res, targets=[100.0, 10.0, 1.0, 0.1])
    assert list(df_agg.columns) == ["algorithm", "nfe", "ecdf"]
    assert np.allclose(df_agg[df_agg["algorithm"] == "Fast"]["nfe"], [10.0, 20.0, 30.0])
    assert np.allclose(df_agg[df_agg["algorithm"] == "Slow"]["nfe"], [10.0, 20.0, 30.0])
    # P_nan's NFE 50, 100 must not appear; Fast beats Slow
    assert df_agg["nfe"].max() == pytest.approx(30.0)
    fast_vals = df_agg[df_agg["algorithm"] == "Fast"]["ecdf"].to_numpy()
    slow_vals = df_agg[df_agg["algorithm"] == "Slow"]["ecdf"].to_numpy()
    assert np.all(np.diff(fast_vals) >= 0.0)
    assert np.all(fast_vals >= slow_vals)
    # At NFE 30, Fast hits all 4 targets on both P1 and P2 => 1.0
    assert fast_vals[-1] == pytest.approx(1.0)
    # At NFE 20, Slow hits 1/4 on P1 and 0/4 on P2 => mean 0.125
    assert slow_vals[1] == pytest.approx(0.125)

    df_by_prob = cml.ecdf_frame(res, targets=[100.0, 10.0, 1.0, 0.1], by_problem=True)
    assert list(df_by_prob.columns) == ["problem", "algorithm", "nfe", "ecdf"]
    assert "P_nan" not in set(df_by_prob["problem"])
    assert len(df_by_prob) == 4 * 3  # 2 valid problems * 2 algos * 3 shared NFEs

    assert res.ecdf(by_problem=False).equals(cml.ecdf_frame(res, by_problem=False))
    assert res.ecdf(by_problem=True).equals(cml.ecdf_frame(res, by_problem=True))
    assert "ecdf_auc" in res.to_dataframe().columns


def test_ecdf_frame_empty_without_valid_problems() -> None:
    p_nan = compute_problem_stats("P", "eng", 2, "A", [1.0], [0.1], f_global=math.nan)
    res = BenchmarkResult(stats={"P": {"A": p_nan}}, wilcoxon_results={}, friedman_ranks={"A": 1.0})
    empty_agg = cml.ecdf_frame(res)
    empty_prob = cml.ecdf_frame(res, by_problem=True)
    assert empty_agg.empty
    assert list(empty_agg.columns) == ["algorithm", "nfe", "ecdf"]
    assert empty_prob.empty
    assert list(empty_prob.columns) == ["problem", "algorithm", "nfe", "ecdf"]


def test_ecdf_handles_non_finite_and_empty_inputs() -> None:
    ctx = MetricContext(f_global=0.0)
    nan_trial = TrialRecord(
        fitness=math.nan,
        nfe=0,
        convergence=[math.nan],
        nfe_trajectory=[math.nan],
    )
    curve = ecdf_curve([nan_trial], ctx, targets=[1.0, 0.1])
    assert curve is not None
    grid, vals = curve
    assert np.all(np.isfinite(grid))
    assert np.all(vals == 0.0)

    good_trial = TrialRecord(fitness=0.5, nfe=20, convergence=[5.0, 0.5], nfe_trajectory=[10.0, 20.0])
    filtered = ecdf_curve([good_trial], ctx, targets=[1.0], nfe_grid=[math.nan, 10.0, 10.0, 20.0])
    assert filtered is not None
    assert filtered[0].tolist() == [10.0, 20.0]
    assert filtered[1].tolist() == [0.0, 1.0]

    assert ecdf_curve([good_trial], ctx, targets=[]) is None
    assert ecdf_curve([good_trial], ctx, targets=[1.0], nfe_grid=[math.nan]) is None
