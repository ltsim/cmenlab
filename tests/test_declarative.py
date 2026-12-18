"""Tests for the declarative API: profile(), create(), Benchmark.execute(), and BenchmarkResults."""

import subprocess
import sys
from pathlib import Path
from typing import Any

import h5py
import menzoo as mz
import numpy as np
import pytest

import cmenlab as cml
import cmenlab.benchmarking.runner as runner_mod
from cmenlab.declarative import _profiles
from cmenlab.problems.base import Problem
from cmenlab.problems.registry import load_problem_suite

ROOT = Path(__file__).resolve().parents[1]
PSO = mz.get_optimizer("PSO")
GWO = mz.get_optimizer("GreyWolfOptimizer")


def _problems() -> list[Problem]:
    return load_problem_suite(suite_type="all", ndim=2, selected_names=["Ackley01"])


@pytest.fixture
def tiny_profile() -> cml.BenchmarkProfile:
    return cml.profile(algorithms={"PSO": PSO, "GWO": GWO}, problems=_problems(), name="Bench")


def test_profile_returns_frozen_benchmark_profile(tiny_profile: cml.BenchmarkProfile) -> None:
    assert isinstance(tiny_profile, cml.BenchmarkProfile)
    assert tiny_profile.name == "Bench"
    assert [name for name, _ in tiny_profile.algorithms] == ["PSO", "GWO"]
    assert tiny_profile.kind == "continuous"


def test_profile_tuple_uses_optimizer_aliases() -> None:
    prof = cml.profile(algorithms=(GWO, PSO), problems=_problems(), name="Aliases")
    assert [name for name, _ in prof.algorithms] == ["GreyWolfOptimizer", "ParticleSwarmOptimization"]


def test_profile_validation_errors() -> None:
    probs = _problems()
    with pytest.raises(TypeError, match="mapping or sequence"):
        cml.profile(algorithms="PSO", problems=probs)
    with pytest.raises(ValueError, match="must not be empty"):
        cml.profile(algorithms=(), problems=probs)
    with pytest.raises(TypeError, match="callable"):
        cml.profile(algorithms={"bad": 123}, problems=probs)
    with pytest.raises(ValueError, match="duplicate algorithm name"):
        cml.profile(algorithms=(PSO, GWO, PSO), problems=probs)
    with pytest.raises(ValueError, match="empty"):
        cml.profile(algorithms=(PSO,), problems=[])
    with pytest.raises(TypeError, match="Problem"):
        cml.profile(algorithms=(PSO,), problems=["Ackley01"])
    with pytest.raises(ValueError, match="non-empty str"):
        cml.profile(algorithms=(PSO,), problems=probs, name="")
    with pytest.raises(ValueError, match="Unknown benchmark kind"):
        cml.profile(algorithms=(PSO,), problems=probs, kind="bogus")  # ty: ignore[invalid-argument-type]


def test_invalid_later_profile_rejected_before_earlier_work(
    monkeypatch: pytest.MonkeyPatch, tiny_profile: cml.BenchmarkProfile
) -> None:
    def _no_work(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("no trial may run when a profile is invalid")

    monkeypatch.setattr(runner_mod, "_run_algorithm_trials", _no_work)
    with pytest.raises(ValueError, match="pop_size must be in"):
        cml.create(tiny_profile, epoch=(10, 10), population=(50, 4), trials=1)


def test_duplicate_profiles_rejected() -> None:
    with pytest.raises(ValueError, match=r"duplicate \(epoch, population\)"):
        _profiles((10, 10), (50, 50))
    assert _profiles((10, 20), (50, 50)) == ((10, 50), (20, 50))


def test_invalid_stop_rejected(tiny_profile: cml.BenchmarkProfile) -> None:
    with pytest.raises(ValueError, match="Unknown stop keys"):
        cml.create(tiny_profile, stop={"max_foo": 3})


def test_scalar_budgets_return_single_profile_results(tiny_profile: cml.BenchmarkProfile) -> None:
    results = cml.create(tiny_profile, epoch=10, population=10, trials=2).execute(njobs=1)
    assert isinstance(results, cml.BenchmarkResults)
    assert len(results) == 1
    assert results.config["suite"] == "Bench"


def test_tuple_budgets_return_multi_profile_results(tiny_profile: cml.BenchmarkProfile) -> None:
    results = cml.create(tiny_profile, epoch=(10, 12), population=(10, 8), trials=2).execute(njobs=1)
    assert isinstance(results, cml.BenchmarkResults)
    assert [(r.config["epoch"], r.config["pop_size"]) for r in results] == [(10, 10), (12, 8)]
    with pytest.raises(ValueError, match="Multiple profiles"):
        _ = results.stats


def test_scalar_broadcasts_over_sequence(tiny_profile: cml.BenchmarkProfile) -> None:
    results = cml.create(tiny_profile, epoch=10, population=(10, 8), trials=2).execute(njobs=1)
    assert [r.config["pop_size"] for r in results] == [10, 8]
    assert all(r.config["epoch"] == 10 for r in results)


def test_mismatched_sequence_lengths_rejected() -> None:
    with pytest.raises(ValueError, match="equal length"):
        _profiles((10, 20), (10, 20, 30))


def test_empty_sequence_rejected() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        _profiles((), ())


def test_create_validation_errors(tiny_profile: cml.BenchmarkProfile) -> None:
    with pytest.raises(TypeError, match="BenchmarkProfile"):
        cml.create("not-a-profile")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="epoch"):
        cml.create(tiny_profile, epoch=0)
    with pytest.raises(ValueError, match="trials"):
        cml.create(tiny_profile, trials=0)
    with pytest.raises(TypeError, match="@metrics"):
        cml.create(tiny_profile, metrics=3)


def test_custom_metric_lands_in_stats_values(tiny_profile: cml.BenchmarkProfile) -> None:
    @cml.metrics
    class Extra:
        ref_algo = "GWO"

        @cml.metric("final_gap")
        def final_gap(self, trials: Any, ctx: Any) -> float:  # noqa: ARG002
            return 1000.0 + len(trials)

    results = cml.create(tiny_profile, metrics=Extra, epoch=10, population=10, trials=2).execute(njobs=1)
    for by_algo in results.stats.values():
        for st in by_algo.values():
            assert st.values["final_gap"] == 1002.0
    assert results.config["ref_algo"] == "GWO"


def test_metrics_instance_accepted(tiny_profile: cml.BenchmarkProfile) -> None:
    @cml.metrics
    class Mine:
        exclude = ("IQR",)

    results = cml.create(tiny_profile, metrics=Mine(), epoch=10, population=10, trials=2).execute(njobs=1)
    for by_algo in results.stats.values():
        for st in by_algo.values():
            assert "IQR" not in st.values


def test_stop_propagates_to_config(tiny_profile: cml.BenchmarkProfile) -> None:
    results = cml.create(tiny_profile, stop=cml.Stop(max_fe=40), epoch=10, population=10, trials=2).execute(
        njobs=1
    )
    stop_cfg = results.config["stop"]
    assert isinstance(stop_cfg, dict)
    assert stop_cfg["max_fe"] == 40


def test_execute_does_not_mutate_problems(tiny_profile: cml.BenchmarkProfile) -> None:
    before = list(tiny_profile.problems)
    cml.create(tiny_profile, epoch=10, population=10, trials=2).execute(njobs=1)
    assert list(tiny_profile.problems) == before
    assert all(a is b for a, b in zip(before, tiny_profile.problems, strict=True))


def test_execute_path_persists_profiles_to_hdf5(tmp_path: Path, tiny_profile: cml.BenchmarkProfile) -> None:
    out = tmp_path / "exp.h5"
    results = cml.create(
        tiny_profile,
        epoch=(10, 12),
        population=(10, 8),
        trials=2,
        save_populations=True,
    ).execute(njobs=1, path=out)
    assert results.path == out
    assert out.exists()
    with h5py.File(out, "r") as h5:
        assert h5.attrs["format_version"] == 2
        assert set(h5.keys()) == {"E10xP10", "E12xP8"}
        assert h5["E10xP10"].attrs["epoch"] == 10
        assert h5["E12xP8"].attrs["pop_size"] == 8


def test_njobs_all_cores_matches_sequential(tiny_profile: cml.BenchmarkProfile) -> None:
    bench = cml.create(tiny_profile, epoch=10, population=10, trials=2)
    seq = bench.execute(njobs=1)
    par = bench.execute(njobs=-1)
    for prob_name, by_algo in seq.stats.items():
        for algo, st in by_algo.items():
            assert par.stats[prob_name][algo].mean == pytest.approx(st.mean)


def test_cec_budget_constants() -> None:
    assert len(cml.CEC_EPOCHS) == 8
    assert len(cml.CEC_POPULATION) == 8
    assert all(e * p == 50_000 for e, p in zip(cml.CEC_EPOCHS, cml.CEC_POPULATION, strict=True))


@pytest.mark.parametrize("script", sorted((ROOT / "examples").glob("*.py")), ids=lambda p: p.name)
def test_examples_run(script: Path, tmp_path: Path) -> None:
    """Every script in examples/ runs to completion (outputs go to a temp cwd)."""
    done = subprocess.run(  # noqa: S603  # fixed interpreter and repo-owned script
        [sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-800:]


def test_epoch_metrics_become_cell_columns() -> None:
    def fit_spread(_positions: np.ndarray, fits: np.ndarray) -> float:
        return float(max(fits) - min(fits))

    prof = cml.profile(
        algorithms=(PSO,),
        problems=cml.search_problems("quick", ndim=5)[:1],
        name="EpochMetrics",
    )
    frame = (
        cml.create(prof, epoch_metrics={"fit_spread": fit_spread}, epoch=10, population=10, trials=2)
        .execute(njobs=2)
        .to_dataframe()
    )
    assert (frame[["fit_spread_mean", "fit_spread_final"]].iloc[0] >= 0.0).all()
