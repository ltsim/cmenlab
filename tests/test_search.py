from collections.abc import Iterable

import pytest

from cmenlab.benchmarking.runner import ALGORITHM_REGISTRY
from cmenlab.problems.base import DimensionError, Problem
from cmenlab.search import search_optimizer, search_problems

MATH_CATEGORIES = {"Opfunu", "ShiftedOpfunu"}
ENG_CATEGORIES = {"Enoppy-Chemical", "Enoppy-Process", "Enoppy-Mechanical"}


def _categories(problems: Iterable[Problem]) -> set[str]:
    return {p.category for p in problems}


def test_cec_filter_returns_all_30_functions_only() -> None:
    problems = search_problems("all", filter="cec", ndim=10)
    assert len(problems) == 30
    assert _categories(problems) == {"CEC2014"}


def test_cec_filter_skips_unsupported_dimensions_in_list() -> None:
    problems = search_problems("all", filter="cec", ndim=[10, 20])
    assert len(problems) == 60
    assert {p.n_dims for p in problems} == {10, 20}


def test_cec_only_unsupported_dimension_raises() -> None:
    with pytest.raises(DimensionError, match=r"CEC2014.*only supports"):
        search_problems("all", filter="cec", ndim=7)


def test_eng_filter_returns_enoppy_only() -> None:
    problems = search_problems("all", filter="eng")
    assert problems
    assert _categories(problems) == ENG_CATEGORIES


def test_math_filter_returns_opfunu_only() -> None:
    problems = search_problems("all", filter="math", ndim=10)
    assert problems
    assert _categories(problems) <= MATH_CATEGORIES
    assert all(p.n_dims == 10 for p in problems)


def test_no_filter_returns_all_suite_and_mixing_domains_raises() -> None:
    problems = search_problems("all", ndim=10)
    assert _categories(problems) == {"Opfunu", "ShiftedOpfunu", "Enoppy-Mechanical", "Enoppy-Process"}
    with pytest.raises(ValueError, match="Cannot mix incompatible benchmark domains"):
        search_problems("math", "eng")


def test_engineering_problems_ignore_ndim_and_are_not_duplicated() -> None:
    with pytest.raises(DimensionError, match="fixed physical dimensions"):
        search_problems("all", filter="eng", ndim=10)
    base = list(search_problems("all", filter="eng"))
    single = search_problems("all", filter="eng", ndim=10, strict_dims=False)
    assert [p.name for p in single] == [p.name for p in base]


def test_suite_name_with_category_filter_narrows_results() -> None:
    problems = search_problems("standard", filter="eng")
    assert problems
    assert _categories(problems) == ENG_CATEGORIES


def test_names_select_explicit_problems() -> None:
    problems = search_problems(names=["F1", "F2"], ndim=10)
    assert [p.category for p in problems] == ["CEC2014", "CEC2014"]


def test_unknown_problem_filter_raises() -> None:
    with pytest.raises(ValueError, match="Unknown problem filter"):
        search_problems("all", filter="bogus")  # ty: ignore[invalid-argument-type]


def test_unknown_suite_raises() -> None:
    with pytest.raises(ValueError, match="Unknown problem group"):
        search_problems("no-such-suite")


def test_optimizer_swarm_filter_lists_swarm_algorithms() -> None:
    assert search_optimizer("all", filter="swarm") == ["PSO", "GWO"]


def test_optimizer_evolutionary_filter() -> None:
    assert search_optimizer("all", filter="evolutionary") == ["GA"]


def test_optimizer_categories_are_disjoint_and_cover_registry() -> None:
    filters: tuple[str, ...] = ("swarm", "evolutionary", "physics", "math", "bio")
    seen: list[str] = []
    for f in filters:
        seen.extend(search_optimizer("all", filter=f))  # type: ignore[arg-type]
    assert len(seen) == len(set(seen))
    assert set(seen) <= set(ALGORITHM_REGISTRY)


def test_optimizer_families_without_members_are_empty() -> None:
    assert search_optimizer("all", filter="physics") == []
    assert search_optimizer("all", filter="bio") == []
