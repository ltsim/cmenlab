"""Tests for typed @cml.benchmark, multi-group search_problems, CEC/RWCO/TSP suites, and DimensionError."""

from __future__ import annotations

import math

import pytest

import cmenlab as cml
from cmenlab.benchmarking.runner import BenchmarkResult
from cmenlab.problems.base import Problem
from cmenlab.problems.opfunu_suite import get_opfunu_problem
from cmenlab.search import ProblemQuery


def test_search_problems_math_lazy_and_eager() -> None:
    query = cml.search_problems("math")
    assert isinstance(query, ProblemQuery)

    sliced = query[:3]
    assert isinstance(sliced, ProblemQuery)
    resolved = sliced.resolve(10)
    assert len(resolved) == 3
    assert all(isinstance(p, Problem) and p.n_dims == 10 for p in resolved)

    eager = cml.search_problems("math", ndim=10)
    assert isinstance(eager, list)
    assert len(eager) == 37
    assert all(isinstance(p, Problem) and p.n_dims == 10 for p in eager)


def test_search_problems_multigroup_and_domain_mismatch() -> None:
    combined = cml.search_problems("math", "cec2019")
    assert isinstance(combined, ProblemQuery)
    assert combined.kind == "continuous"
    assert combined.groups == ("math", "cec2019")
    probs_10d = combined.resolve(10, strict_dims=False)
    assert {"Opfunu", "CEC2019"} <= {p.category for p in probs_10d}

    with pytest.raises(ValueError, match="incompatible benchmark domains"):
        cml.search_problems("math", "eng")
    with pytest.raises(ValueError, match="incompatible benchmark domains"):
        cml.search_problems("math", "tsp")


def test_dimension_error_is_value_error_and_rejects_ndim_1() -> None:
    assert issubclass(cml.DimensionError, ValueError)

    class BadDimBench:
        algorithms = ("GWO",)
        problems = cml.search_problems("math")

    with pytest.raises(cml.DimensionError):
        cml.benchmark(kind="continuous", ndim=(1, 5), seed=42)(BadDimBench)


@pytest.mark.parametrize("ndim", [2, 5])
def test_lennard_jones_dimension_rules(ndim: int) -> None:
    with pytest.raises(cml.DimensionError):
        get_opfunu_problem("LennardJones", ndim=ndim)

    with pytest.raises(cml.DimensionError):
        cml.search_problems("math", ndim=ndim, strict_dims=True)

    relaxed = cml.search_problems("math", ndim=ndim, strict_dims=False)
    assert len(relaxed) == 36
    assert not any("LennardJones" in p.name for p in relaxed)


def test_cec2019_canonical_and_strict_dims() -> None:
    canonical = cml.search_problems("cec2019").resolve()
    assert len(canonical) == 10
    assert [p.n_dims for p in canonical] == [9, 16, 18, 10, 10, 10, 10, 10, 10, 10]

    with pytest.raises(cml.DimensionError):
        cml.search_problems("cec2019", ndim=10, strict_dims=True)

    relaxed = cml.search_problems("cec2019", ndim=10, strict_dims=False)
    assert len(relaxed) == 7
    assert all(p.n_dims == 10 for p in relaxed)


def test_fixed_dimension_kinds_reject_ndim() -> None:
    with pytest.raises(cml.DimensionError):
        cml.search_problems("eng-mechanical", ndim=10)
    with pytest.raises(cml.DimensionError):
        cml.search_problems("tsp", ndim=10)

    class MechWithDim:
        algorithms = ("GWO",)
        problems = cml.search_problems("eng-mechanical")

    with pytest.raises(cml.DimensionError):
        cml.benchmark(kind="constrained", ndim=10)(MechWithDim)

    class TspWithDim:
        algorithms = ("GWO",)
        problems = cml.search_problems("tsp")

    with pytest.raises(cml.DimensionError):
        cml.benchmark(kind="combinatorial", ndim=10)(TspWithDim)


def test_engineering_rwco_subgroups_and_union() -> None:
    expected = [
        ("eng-chemical", 7, "Enoppy-Chemical"),
        ("eng-process", 7, "Enoppy-Process"),
        ("eng-mechanical", 10, "Enoppy-Mechanical"),
    ]
    for group, count, category in expected:
        probs = cml.search_problems(group).resolve()
        assert len(probs) == count
        assert {p.category for p in probs} == {category}

    all_eng = cml.search_problems("eng").resolve()
    assert len(all_eng) == 24
    assert {p.category for p in all_eng} == {
        "Enoppy-Chemical",
        "Enoppy-Process",
        "Enoppy-Mechanical",
    }


def test_combinatorial_tsp_end_to_end() -> None:
    @cml.benchmark(kind="combinatorial", seed=7)
    class TspBench:
        algorithms = ("GWO",)
        problems = cml.search_problems("tsp")[:1]

    result = cml.run(TspBench, epoch=3, pop_size=6, n_trials=1, n_jobs=1)
    assert isinstance(result, BenchmarkResult)
    assert result.config["kind"] == "combinatorial"
    assert result.config["seed_base"] == 7

    prob = cml.search_problems("tsp")[:1].resolve()[0]
    st = result.stats[prob.name]["GWO"]
    assert math.isfinite(st.best)
    if prob.f_global is not None:
        assert st.best >= prob.f_global - 1e-9


def test_multidim_continuous_benchmark() -> None:
    @cml.benchmark(kind="continuous", ndim=(2, 5), seed=7, strict_dims=False)
    class QuickBench:
        algorithms = ("GWO",)
        problems = cml.search_problems("quick")

    results = cml.run(QuickBench, epoch=2, pop_size=5, n_trials=1, n_jobs=1)
    assert isinstance(results, list)
    assert len(results) == 2
    assert [r.config["ndim"] for r in results] == [2, 5]
    assert all(r.config["kind"] == "continuous" for r in results)
    assert all(r.config["seed_base"] == 7 for r in results)
