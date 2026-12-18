"""Runner behaviour: stopping rules, process-level parallelism and empty input."""

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import menzoo as mz
import numpy as np
import pytest

import cmenlab.benchmarking.runner as runner_mod
from cmenlab.benchmarking.runner import BenchmarkRunner
from cmenlab.benchmarking.stop import Stop
from cmenlab.benchmarking.trial import run_trial
from cmenlab.problems.base import Problem
from cmenlab.problems.registry import load_problem_suite

GWO = mz.get_optimizer("GreyWolfOptimizer")
GA = mz.get_optimizer("GA")
PSO = mz.get_optimizer("PSO")
ALGOS = {"GWO": GWO, "GA": GA, "PSO": PSO}


def _sphere(ndim: int = 5) -> Problem:
    return Problem(
        name="Sphere5",
        fn=lambda x: float(np.sum(np.asarray(x) ** 2)),
        low=[-5.0] * ndim,
        up=[5.0] * ndim,
        category="Test",
        f_global=0.0,
    )


def _flat(ndim: int = 5) -> Problem:
    return Problem(
        name="Flat5",
        fn=lambda _x: 1.0,
        low=[-5.0] * ndim,
        up=[5.0] * ndim,
        category="Test",
        f_global=1.0,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_fe": -1},
        {"max_fe": 0},
        {"max_epoch": 0},
        {"max_early_stop": True},
        {"max_time": 0.0},
        {"max_time": -2.0},
        {"max_fe": 9},
        {"max_time": 0.05},
        {"max_early_stop": 100_001},
        {"max_epoch": 10_000_001},
        {},
    ],
)
def test_stop_rejects_invalid_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"must|Stop needs"):
        Stop(**kwargs)  # invalid on purpose


def test_stop_maps_to_termination_keys() -> None:
    stop = Stop.coerce({"max_fe": 100, "max_time": 2.5})
    assert stop == Stop(max_fe=100, max_time=2.5)
    assert stop is not None
    assert stop.to_termination() == {"max_fe": 100, "max_time": 2.5}
    assert Stop.coerce(None) is None
    with pytest.raises(ValueError, match="Unknown stop keys"):
        Stop.coerce({"max_iter": 10})


def test_max_early_stop_ends_before_max_fe_on_flat_function() -> None:
    runner = BenchmarkRunner(
        algorithms={"GWO": GWO},
        epoch=200,
        pop_size=10,
        n_trials=2,
        seed_base=7,
        stop=Stop(max_early_stop=3),
    )
    res = runner.run([_flat()], verbose=False)
    assert res.config["stop"] == {"max_early_stop": 3, "max_fe": 2010}
    st = res.stats["Flat5"]["GWO"]
    assert max(st.trials_nfe) < 2000


def test_max_early_stop_reason_is_recorded() -> None:
    trial = run_trial(
        GWO,
        _flat(),
        epoch=200,
        pop_size=10,
        seed=1,
        termination=Stop(max_early_stop=3).to_termination(),
    )
    assert trial["stop_reason"] == "early_stop"
    assert trial["nfe"] < 2000


def test_max_time_cuts_a_long_run() -> None:
    trial = run_trial(
        GWO,
        _sphere(),
        epoch=100_000,
        pop_size=10,
        seed=3,
        termination=Stop(max_time=0.2).to_termination(),
    )
    assert trial["stop_reason"] == "time"
    assert trial["runtime_s"] < 10.0
    assert trial["nfe"] < 100_000 * 10


def test_default_exact_nfe_reports_fe_reason() -> None:
    trial = run_trial(
        GWO, _sphere(), epoch=5, pop_size=10, seed=5, termination={"max_fe": 50}
    )
    assert trial["stop_reason"] == "fe"


def test_n_jobs_parallel_matches_sequential() -> None:
    problems = [_sphere(), _flat()]
    kwargs: dict[str, Any] = {
        "algorithms": {"GWO": GWO, "GA": GA},
        "epoch": 5,
        "pop_size": 10,
        "n_trials": 2,
        "seed_base": 123,
    }
    seq = BenchmarkRunner(n_jobs=1, **kwargs).run(problems, verbose=False)
    par = BenchmarkRunner(n_jobs=2, **kwargs).run(problems, verbose=False)
    for prob in problems:
        for algo in ("GWO", "GA"):
            s = seq.stats[prob.name][algo]
            p = par.stats[prob.name][algo]
            assert s.trials_fitness == p.trials_fitness
            assert s.trials_nfe == p.trials_nfe


def test_run_empty_problem_list_returns_empty_result() -> None:
    res = BenchmarkRunner(algorithms={"GWO": GWO}, epoch=3, pop_size=5, n_trials=1).run([], verbose=False)
    assert res.stats == {}
    assert res.population_traces == {}


def test_sequential_run_survives_later_problem_creation() -> None:
    """Regression: PSO crashed on earlier problems after problems of other dims were created."""
    problems = load_problem_suite(suite_type="quick", ndim=5, selected_names=["Ackley01"])
    load_problem_suite(suite_type="enoppy-all", ndim=5)  # other ndims created after
    res = BenchmarkRunner(algorithms={"PSO": PSO}, epoch=5, pop_size=10, n_trials=1, n_jobs=1).run(
        problems, verbose=False
    )
    assert res.stats


@pytest.mark.parametrize(
    ("epoch", "pop_size", "match"),
    [
        (0, 10, "epoch must be in"),
        (5, 4, "pop_size must be in"),
    ],
)
def test_invalid_budget_rejected_before_any_trial(epoch: int, pop_size: int, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        BenchmarkRunner(algorithms={"GWO": GWO}, epoch=epoch, pop_size=pop_size, n_trials=1)


def test_small_budget_allowed_when_exact_nfe_disabled() -> None:
    runner = BenchmarkRunner(algorithms={"GWO": GWO}, epoch=1, pop_size=5, n_trials=1, exact_nfe=False)
    assert runner.epoch == 1


def test_duplicate_problem_names_rejected_before_any_trial(monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_work(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("trials must not start")

    monkeypatch.setattr(runner_mod, "_run_algorithm_trials", _no_work)
    with pytest.raises(ValueError, match="unique"):
        BenchmarkRunner(algorithms={"GWO": GWO}, epoch=5, pop_size=10, n_trials=1).run(
            [_sphere(), _sphere()], verbose=False
        )


def test_single_task_never_builds_a_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_pool(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("one task must run sequentially")

    monkeypatch.setattr(runner_mod, "ProcessPoolExecutor", _no_pool)
    res = BenchmarkRunner(algorithms={"GWO": GWO}, epoch=5, pop_size=10, n_trials=1, n_jobs=4).run(
        [_sphere()], verbose=False
    )
    assert "GWO" in res.stats["Sphere5"]


def test_pool_problems_global_is_cleared_after_parallel_run() -> None:
    BenchmarkRunner(algorithms={"GWO": GWO, "GA": GA}, epoch=5, pop_size=10, n_trials=1, n_jobs=2).run(
        [_sphere(), _flat()], verbose=False
    )
    assert runner_mod._POOL_PROBLEMS == []  # noqa: SLF001
    assert runner_mod._POOL_SETTINGS == []  # noqa: SLF001


def test_worker_failure_surfaces_without_draining_queue() -> None:
    """A failing task must raise promptly instead of waiting for the slow tasks still queued."""

    def _boom(_x: object) -> float:
        raise RuntimeError("boom")

    def _slow(x: object) -> float:
        time.sleep(0.02)
        return float(np.sum(np.asarray(x) ** 2))

    boom = Problem(
        name="Boom5",
        fn=_boom,
        low=[-5.0] * 5,
        up=[5.0] * 5,
        category="Test",
        f_global=0.0,
    )
    slow = [
        Problem(
            name=f"Slow{i}",
            fn=_slow,
            low=[-5.0] * 5,
            up=[5.0] * 5,
            category="Test",
        )
        for i in range(3)
    ]
    runner = BenchmarkRunner(algorithms=ALGOS, epoch=20, pop_size=10, n_trials=1, n_jobs=2)
    start = time.perf_counter()
    with pytest.raises(RuntimeError, match="boom"):
        runner.run([boom, *slow], verbose=False)
    # 12 slow tasks of ~1 s each on 2 workers would take ~6 s if the queue were drained.
    assert time.perf_counter() - start < 4.0
    assert runner_mod._POOL_PROBLEMS == []  # noqa: SLF001
    assert runner_mod._POOL_SETTINGS == []  # noqa: SLF001


def test_stop_reason_is_per_trial_on_a_shared_clone() -> None:
    """Every trial shares one problem clone; a cumulative nfe counter would mislabel later trials as fe."""
    res = BenchmarkRunner(
        algorithms={"GWO": GWO},
        epoch=3,
        pop_size=10,
        n_trials=3,
        n_jobs=1,
        exact_nfe=False,
        stop=Stop(max_epoch=3),
    ).run([_sphere()], verbose=False)
    st = res.stats["Sphere5"]["GWO"]
    assert st.stop_reasons == {"epoch": 3}


def test_stop_reason_ties_resolve_by_priority() -> None:
    """On a flat function early stop and the FE budget fire at the same epoch end; early stop wins."""
    trial = run_trial(
        GWO, _flat(), 200, 10, seed=1, termination={"max_early_stop": 3, "max_fe": 50}
    )
    assert (trial["stop_reason"], trial["nfe"]) == ("early_stop", 50)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_each_trial_is_its_own_process_task(tmp_path: Path) -> None:
    """One (problem, algorithm) pair still spreads its trials over several workers, with equal results."""
    log = tmp_path / "pids"
    script = f"""
import os, time
import menzoo as mz
import numpy as np
from cmenlab.benchmarking.runner import BenchmarkRunner
from cmenlab.problems.base import Problem

log = {str(log)!r}
gwo = mz.get_optimizer("GreyWolfOptimizer")

def _logging_model(**kwargs):
    with open(log, "a") as handle:
        handle.write(f"{{os.getpid()}}\\n")
    time.sleep(0.2)
    return gwo(**kwargs)

algos = {{"LoggingGWO": _logging_model}}
prob = Problem(
    name="Sphere5",
    fn=lambda x: float(np.sum(np.asarray(x) ** 2)),
    low=[-5.0] * 5,
    up=[5.0] * 5,
    category="Test",
    f_global=0.0,
)
parallel = (
    BenchmarkRunner(algorithms=algos, epoch=5, pop_size=10, n_trials=4, n_jobs=4)
    .run([prob], verbose=False)
    .stats["Sphere5"]["LoggingGWO"]
    .trials_fitness
)
with open(log) as fh:
    worker_pids = set(fh.read().split()) - {{str(os.getpid())}}
assert len(worker_pids) > 1, worker_pids
seq = (
    BenchmarkRunner(algorithms=algos, epoch=5, pop_size=10, n_trials=4, n_jobs=1)
    .run([prob], verbose=False)
    .stats["Sphere5"]["LoggingGWO"]
    .trials_fitness
)
assert parallel == seq
"""
    subprocess.run([sys.executable, "-c", script], check=True)  # noqa: S603


def test_default_budget_runs_every_epoch() -> None:
    res = BenchmarkRunner(algorithms={"GWO": GWO}, epoch=7, pop_size=10, n_trials=1, n_jobs=1).run(
        [_sphere()], verbose=False
    )
    st = res.stats["Sphere5"]["GWO"]
    assert res.config["stop"] == {"max_fe": 80}
    assert st.trials_nfe == [80]
    assert len(st.trials_convergence[0]) == 7


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_pool_forks_without_deadlock_warning() -> None:
    script = """
import warnings
import menzoo as mz
import numpy as np
from cmenlab.benchmarking.runner import BenchmarkRunner
from cmenlab.problems.base import Problem

GWO = mz.get_optimizer("GreyWolfOptimizer")
prob = Problem(
    name="Sphere5",
    fn=lambda x: float(np.sum(np.asarray(x) ** 2)),
    low=[-5.0] * 5,
    up=[5.0] * 5,
    category="Test",
    f_global=0.0,
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    BenchmarkRunner(algorithms={"GWO": GWO}, epoch=3, pop_size=10, n_trials=4, n_jobs=2).run(
        [prob], verbose=False
    )
fork_warnings = [str(w.message) for w in caught if "fork" in str(w.message)]
assert not fork_warnings, fork_warnings
"""
    subprocess.run([sys.executable, "-c", script], check=True)  # noqa: S603


def test_a_live_thread_makes_the_run_sequential() -> None:
    import threading  # noqa: PLC0415

    stop = threading.Event()
    thread = threading.Thread(target=stop.wait)
    thread.start()
    try:
        with pytest.warns(RuntimeWarning, match="running sequentially"):
            res = BenchmarkRunner(algorithms={"GWO": GWO}, epoch=3, pop_size=10, n_trials=2, n_jobs=2).run(
                [_sphere()], verbose=False
            )
    finally:
        stop.set()
        thread.join()
    assert res.stats["Sphere5"]["GWO"].n_trials == 2


@pytest.mark.parametrize("mode", ["single", "multithread", "multiprocess", "auto"])
def test_execution_modes_match_sequential(mode: runner_mod.ExecutionMode) -> None:
    problems = [_sphere()]
    base = BenchmarkRunner(
        algorithms={"GWO": GWO}, epoch=4, pop_size=10, n_trials=2, n_jobs=1, mode="single"
    ).run(problems, verbose=False)
    res = BenchmarkRunner(algorithms={"GWO": GWO}, epoch=4, pop_size=10, n_trials=2, n_jobs=2, mode=mode).run(
        problems, verbose=False
    )
    assert res.stats["Sphere5"]["GWO"].trials_fitness == base.stats["Sphere5"]["GWO"].trials_fitness
    assert res.config["mode"] in {"single", "multithread", "multiprocess"}
    if mode != "auto":
        assert res.config["mode"] == mode


def test_invalid_execution_mode_rejected() -> None:
    with pytest.raises(ValueError, match="mode must be one of"):
        BenchmarkRunner(algorithms={"GWO": GWO}, epoch=4, pop_size=10, n_trials=1, mode="bogus")  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("mode", "n_jobs", "expected_parallel"),
    [
        ("single", 1, None),
        ("single", 2, None),
        ("multithread", 2, False),
        ("multiprocess", 2, False),
    ],
)
def test_cmenpy_parallel_kwarg_by_mode(
    monkeypatch: pytest.MonkeyPatch,
    mode: runner_mod.ExecutionMode,
    n_jobs: int,
    *,
    expected_parallel: bool | None,
) -> None:
    seen: list[bool | None] = []
    real_run_trial = runner_mod.run_trial

    def _spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("parallel"))
        return real_run_trial(*args, **kwargs)

    monkeypatch.setattr(runner_mod, "run_trial", _spy)
    monkeypatch.setattr(runner_mod, "_fork_is_safe", lambda: False)  # inspect parent-process calls cleanly
    if mode == "multiprocess":
        with pytest.warns(RuntimeWarning, match="running sequentially"):
            BenchmarkRunner(
                algorithms={"GWO": GWO}, epoch=2, pop_size=10, n_trials=2, n_jobs=n_jobs, mode=mode
            ).run([_sphere()], verbose=False)
    else:
        BenchmarkRunner(
            algorithms={"GWO": GWO}, epoch=2, pop_size=10, n_trials=2, n_jobs=n_jobs, mode=mode
        ).run([_sphere()], verbose=False)
    assert seen
    assert all(p is expected_parallel for p in seen)


def test_run_trial_passes_parallel_flag_only_when_not_none() -> None:
    captured: list[dict[str, Any]] = []

    def _recording(**kwargs: Any) -> Any:
        captured.append(dict(kwargs))
        return GWO(**kwargs)

    run_trial(_recording, _sphere(), 2, 10, seed=1, parallel=None)
    run_trial(_recording, _sphere(), 2, 10, seed=1, parallel=False)
    assert "parallel" not in captured[0]
    assert captured[1]["parallel"] is False
