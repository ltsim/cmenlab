"""Tests for the declarative API: @benchmark, @metrics/@metric wiring, and run()."""

import subprocess
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

import cmenlab as cml
import cmenlab.benchmarking.runner as runner_mod
from cmenlab.benchmarking.runner import BenchmarkResult
from cmenlab.declarative import _profiles
from cmenlab.problems.base import Problem
from cmenlab.problems.registry import load_problem_suite

ROOT = Path(__file__).resolve().parents[1]


def _problems() -> list[Problem]:
    return load_problem_suite(suite_type="all", ndim=2, selected_names=["Ackley01"])


def _make_bench(**attrs: Any) -> Any:
    body: dict[str, Any] = {"algorithms": ("PSO", "GWO"), "problems": _problems()}
    body.update(attrs)
    cls = type("Bench", (), body)
    return cml.benchmark(cls)


@pytest.fixture
def tiny_bench() -> Any:
    return _make_bench()


def test_benchmark_marks_class_and_returns_same_object() -> None:
    cls = _make_bench()
    assert getattr(cls, "__cmenlab_benchmark__", False) is True


def test_benchmark_accepts_instance() -> None:
    class Inst:
        algorithms = ("PSO",)
        problems = _problems()

    inst = cml.benchmark(Inst())
    assert getattr(inst, "__cmenlab_benchmark__", False) is True


def test_unknown_algorithm_lists_valid_names() -> None:
    with pytest.raises(ValueError, match="FOO") as exc:
        _make_bench(algorithms=("PSO", "FOO"))
    assert "GWO" in str(exc.value)


def test_bare_string_algorithms_rejected() -> None:
    with pytest.raises(TypeError, match="tuple or list"):
        _make_bench(algorithms="PSO")


def test_empty_algorithms_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        _make_bench(algorithms=())


def test_empty_problems_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        _make_bench(problems=[])


def test_non_problem_entries_rejected() -> None:
    with pytest.raises(TypeError, match="Problem"):
        _make_bench(problems=["Ackley01"])


def test_duplicate_algorithms_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate names"):
        _make_bench(algorithms=("PSO", "GWO", "PSO"))


def test_invalid_later_profile_rejected_before_earlier_work(monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_work(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("no trial may run when a profile is invalid")

    monkeypatch.setattr(runner_mod, "_run_algorithm_trials", _no_work)
    with pytest.raises(ValueError, match="pop_size must be in"):
        cml.run(_make_bench(), epoch=(10, 10), pop_size=(50, 4), n_trials=1, n_jobs=1)


def test_duplicate_profiles_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate \\(epoch, pop_size\\)"):
        _profiles((10, 10), (50, 50))
    assert _profiles((10, 20), (50, 50)) == [(10, 50), (20, 50)]


def test_invalid_stop_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown stop keys"):
        _make_bench(stop={"max_foo": 3})


def test_scalar_budgets_return_single_result(tiny_bench: Any) -> None:
    result = cml.run(tiny_bench, epoch=10, pop_size=10, n_trials=2, n_jobs=1)
    assert isinstance(result, BenchmarkResult)
    assert result.config["suite"] == "Bench"


def test_tuple_budgets_return_list_of_results(tiny_bench: Any) -> None:
    results = cml.run(tiny_bench, epoch=(10, 12), pop_size=(10, 8), n_trials=2, n_jobs=1)
    assert isinstance(results, list)
    assert [(r.config["epoch"], r.config["pop_size"]) for r in results] == [(10, 10), (12, 8)]


def test_scalar_broadcasts_over_sequence(tiny_bench: Any) -> None:
    results = cml.run(tiny_bench, epoch=10, pop_size=(10, 8), n_trials=2, n_jobs=1)
    assert isinstance(results, list)
    assert [r.config["pop_size"] for r in results] == [10, 8]
    assert all(r.config["epoch"] == 10 for r in results)


def test_mismatched_sequence_lengths_rejected() -> None:
    with pytest.raises(ValueError, match="equal length"):
        _profiles((10, 20), (10, 20, 30))


def test_empty_sequence_rejected() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        _profiles((), ())


def test_non_positive_budget_rejected(tiny_bench: Any) -> None:
    with pytest.raises(ValueError, match="epoch"):
        cml.run(tiny_bench, epoch=0, n_jobs=1)
    with pytest.raises(ValueError, match="n_trials"):
        cml.run(tiny_bench, n_trials=0, n_jobs=1)


def test_metrics_must_be_class_or_instance(tiny_bench: Any) -> None:
    with pytest.raises(TypeError, match="@metrics"):
        cml.run(tiny_bench, metrics=3, n_jobs=1)


def test_custom_metric_lands_in_stats_values() -> None:
    @cml.metrics
    class Extra:
        ref_algo = "GWO"

        @cml.metric("final_gap")
        def final_gap(self, trials: Any, ctx: Any) -> float:  # noqa: ARG002  # ctx unused in this check
            return 1000.0 + len(trials)

    bench = _make_bench()
    result = cml.run(bench, metrics=Extra, epoch=10, pop_size=10, n_trials=2, n_jobs=1)
    assert isinstance(result, BenchmarkResult)
    for by_algo in result.stats.values():
        for st in by_algo.values():
            assert st.values["final_gap"] == 1002.0
    assert result.config["ref_algo"] == "GWO"


def test_metrics_instance_accepted(tiny_bench: Any) -> None:
    @cml.metrics
    class Mine:
        exclude = ("IQR",)

    result = cml.run(tiny_bench, metrics=Mine(), epoch=10, pop_size=10, n_trials=2, n_jobs=1)
    assert isinstance(result, BenchmarkResult)
    for by_algo in result.stats.values():
        for st in by_algo.values():
            assert "IQR" not in st.values


def test_stop_argument_overrides_class_attribute() -> None:
    bench = _make_bench(stop=cml.Stop(max_fe=500))
    result = cml.run(bench, stop={"max_fe": 30}, epoch=10, pop_size=10, n_trials=2, n_jobs=1)
    assert isinstance(result, BenchmarkResult)
    stop_cfg = result.config["stop"]
    assert isinstance(stop_cfg, dict)
    assert stop_cfg["max_fe"] == 30


def test_class_stop_propagates_when_no_argument() -> None:
    bench = _make_bench(stop=cml.Stop(max_fe=40))
    result = cml.run(bench, epoch=10, pop_size=10, n_trials=2, n_jobs=1)
    assert isinstance(result, BenchmarkResult)
    stop_cfg = result.config["stop"]
    assert isinstance(stop_cfg, dict)
    assert stop_cfg["max_fe"] == 40


def test_run_does_not_mutate_problems(tiny_bench: Any) -> None:
    before = list(tiny_bench.problems)
    cml.run(tiny_bench, epoch=10, pop_size=10, n_trials=2, n_jobs=1)
    assert tiny_bench.problems == before
    assert all(a is b for a, b in zip(before, tiny_bench.problems, strict=True))


def test_populations_path_consolidates_profiles(tmp_path: Path, tiny_bench: Any) -> None:
    out = tmp_path / "pops.h5"
    results = cml.run(
        tiny_bench,
        epoch=(10, 12),
        pop_size=(10, 8),
        n_trials=2,
        n_jobs=1,
        populations=out,
    )
    assert isinstance(results, list)
    assert out.exists()
    with h5py.File(out, "r") as h5:
        assert set(h5.keys()) == {"E10xP10", "E12xP8"}
        assert h5["E10xP10"].attrs["epoch"] == 10
        assert h5["E12xP8"].attrs["pop_size"] == 8


def test_n_jobs_all_cores_matches_sequential(tiny_bench: Any) -> None:
    seq = cml.run(tiny_bench, epoch=10, pop_size=10, n_trials=2, n_jobs=1)
    par = cml.run(tiny_bench, epoch=10, pop_size=10, n_trials=2, n_jobs=-1)
    assert isinstance(seq, BenchmarkResult)
    assert isinstance(par, BenchmarkResult)
    for prob_name, by_algo in seq.stats.items():
        for algo, st in by_algo.items():
            assert par.stats[prob_name][algo].mean == pytest.approx(st.mean)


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

    @cml.benchmark
    class B:
        algorithms = ("PSO",)
        problems = cml.search_problems("quick", ndim=5)[:1]

    frame = cml.run(
        B, epoch_metrics={"fit_spread": fit_spread}, epoch=10, pop_size=10, n_trials=2, n_jobs=2
    ).to_dataframe()
    assert (frame[["fit_spread_mean", "fit_spread_final"]].iloc[0] >= 0.0).all()
