"""Statistical inference across trials and problems: Wilcoxon, Holm-Bonferroni, Friedman."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
from scipy.stats import f as f_dist
from scipy.stats import friedmanchisquare, mannwhitneyu, norm, wilcoxon

from cmenlab.measures.base import ProblemAlgorithmStats

_K = TypeVar("_K")


@dataclass
class WilcoxonComparison:
    """Wilcoxon rank-sum (Mann-Whitney U) comparison between target and baseline."""

    problem_name: str
    baseline_algorithm: str
    target_algorithm: str = ""
    target_mean: float = 0.0
    baseline_mean: float = 0.0
    mean_diff: float = 0.0  # difference of means; positive means target is better
    improvement_pct: float = 0.0  # Percentage improvement over baseline
    statistic: float = 0.0  # Mann-Whitney U of the target
    z_score: float = 0.0  # Standard normal Z approximation
    p_value: float = 1.0  # Two-sided p-value
    effect_size_r: float = 0.0  # Rank-biserial correlation, positive when the target is better
    sign: str = "="  # '+', '=', or '-'
    p_value_holm: float = 1.0
    sign_holm: str = "="


@dataclass
class FriedmanTestResult:
    """Omnibus Friedman chi-square and Iman-Davenport F-test across problems."""

    chi2_f: float
    iman_davenport_ff: float
    p_value_chi2: float
    p_value_ff: float
    n_problems: int
    k_algorithms: int


def _rank_sum_z(x: np.ndarray, y: np.ndarray, u_x: float) -> float:
    """Normal approximation of ``U``, tie-corrected; positive when ``x`` tends to be lower."""
    n1, n2 = len(x), len(y)
    total = n1 + n2
    _, counts = np.unique(np.concatenate([x, y]), return_counts=True)
    tie = float(np.sum(counts**3 - counts)) / (total * (total - 1))
    var = n1 * n2 / 12.0 * ((total + 1) - tie)
    return (n1 * n2 / 2.0 - u_x) / math.sqrt(var) if var > 0.0 else 0.0


def compute_wilcoxon_test(  # noqa: PLR0913  # public API; the test is one linear procedure
    fitness_target: list[float],
    fitness_baseline: list[float],
    *,
    alpha: float = 0.05,
    problem_name: str = "",
    target_name: str = "",
    baseline_name: str = "",
    maximize: bool = False,
) -> WilcoxonComparison:
    """Wilcoxon rank-sum (Mann-Whitney U) test of target vs baseline over independent trials.

    Trials of two algorithms are independent samples, so the result does not depend on their order.
    Reports ``U`` (target), its tie-corrected ``Z``, the two-sided p-value, the rank-biserial effect size
    ``r = 1 - 2U / (n1 n2)`` (positive when the target is better), the mean difference and improvement,
    and the sign (+ / = / -), '+' meaning the target is better (higher fitness when ``maximize``).
    ``±inf`` are replaced by sentinels beyond the finite values; fewer than three trials claim nothing.
    """
    # x, y are oriented so that lower is always better; reported means stay raw
    orient = -1.0 if maximize else 1.0
    x = orient * np.asarray(fitness_target, dtype=float)
    y = orient * np.asarray(fitness_baseline, dtype=float)

    target_mean = orient * float(np.mean(x)) if len(x) > 0 else 0.0
    baseline_mean = orient * float(np.mean(y)) if len(y) > 0 else 0.0
    mean_diff = orient * (baseline_mean - target_mean)
    denom = abs(baseline_mean) if abs(baseline_mean) > 1e-12 else 1.0
    improvement_pct = (mean_diff / denom) * 100.0
    base = WilcoxonComparison(
        problem_name=problem_name,
        target_algorithm=target_name,
        baseline_algorithm=baseline_name,
        target_mean=target_mean,
        baseline_mean=baseline_mean,
        mean_diff=mean_diff,
        improvement_pct=improvement_pct,
    )
    if min(len(x), len(y)) < 3:
        return base  # too few runs for a test: no win or loss is claimed

    both = np.concatenate([x, y])
    finite = both[np.isfinite(both)]
    if finite.size < both.size:
        low, high = (float(np.min(finite)), float(np.max(finite))) if finite.size else (0.0, 0.0)
        span = max(high - low, 1.0)
        x = np.where(np.isposinf(x), high + span + 1.0, np.where(np.isneginf(x), low - span - 1.0, x))
        y = np.where(np.isposinf(y), high + span + 1.0, np.where(np.isneginf(y), low - span - 1.0, y))
    if np.all(np.concatenate([x, y]) == x[0]):
        return base  # every trial has the same value

    res = mannwhitneyu(x, y, alternative="two-sided")
    u_x, p_val = float(res.statistic), float(res.pvalue)
    if math.isnan(p_val):
        raise ValueError(f"scipy.stats.mannwhitneyu returned a NaN p-value for n={len(x)}, {len(y)}")
    half = len(x) * len(y) / 2.0
    sign = "=" if p_val >= alpha or u_x == half else ("+" if u_x < half else "-")
    base.statistic = u_x
    base.z_score = _rank_sum_z(x, y, u_x)
    base.p_value = p_val
    base.effect_size_r = 1.0 - u_x / half
    base.sign = sign
    return base


def _oriented_mean(stats: ProblemAlgorithmStats) -> float:
    """Mean fitness with the sign flipped for maximisation, so lower is always better."""
    return -stats.mean if stats.maximize else stats.mean


def compute_friedman_ranks(
    all_stats: dict[str, dict[str, ProblemAlgorithmStats]],
) -> dict[str, float]:
    """Compute Friedman average rank for each algorithm across problems.

    all_stats: {problem_name: {algorithm_name: ProblemAlgorithmStats}}
    Rank 1 = best mean fitness (lowest, or highest for maximisation). A NaN mean (metric excluded or not
    computed) ranks last, and NaN means tie with each other.
    """
    if not all_stats:
        return {}
    algorithms = sorted(next(iter(all_stats.values())).keys())
    ranks_by_algo: dict[str, list[float]] = {algo: [] for algo in algorithms}

    for algo_dict in all_stats.values():
        means = [(algo, _oriented_mean(algo_dict[algo])) for algo in algorithms if algo in algo_dict]
        means.sort(key=lambda item: (math.isnan(item[1]), 0.0 if math.isnan(item[1]) else item[1]))

        n = len(means)
        i = 0
        while i < n:
            j = i
            while j < n - 1:
                a, b = means[j][1], means[j + 1][1]
                if math.isnan(a) or math.isnan(b):
                    tied = math.isnan(a) and math.isnan(b)
                elif math.isinf(a) and math.isinf(b):
                    tied = (a > 0) == (b > 0)
                else:
                    tied = bool(np.isclose(a, b, rtol=0.0, atol=1e-12))
                if not tied:
                    break
                j += 1
            avg_rank = (i + 1 + j + 1) / 2.0
            for k in range(i, j + 1):
                ranks_by_algo[means[k][0]].append(avg_rank)
            i = j + 1

    return {algo: float(np.mean(r_list)) for algo, r_list in ranks_by_algo.items()}


def _holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values, aligned with the input order."""
    m = len(p_values)
    order = sorted(range(m), key=p_values.__getitem__)
    adjusted = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        prev = max(prev, min(1.0, (m - rank) * p_values[idx]))
        adjusted[idx] = float(prev)
    return adjusted


def apply_holm_bonferroni(
    wilcoxon_results: dict[str, dict[str, WilcoxonComparison]],
    alpha: float = 0.05,
    stats: dict[str, dict[str, ProblemAlgorithmStats]] | None = None,
) -> None:
    """Apply Holm-Bonferroni step-down adjustment across non-reference pairwise tests."""
    groups: dict[int | None, list[WilcoxonComparison]] = {}
    for prob_name, algo_dict in wilcoxon_results.items():
        group_key: int | None = None
        if stats is not None:
            prob_stats = stats.get(prob_name)
            if prob_stats is not None and len(prob_stats) > 0:
                group_key = next(iter(prob_stats.values())).ndim
        for comp in algo_dict.values():
            if comp.target_algorithm != comp.baseline_algorithm:
                groups.setdefault(group_key, []).append(comp)

    for comps in groups.values():
        for comp, adj_p in zip(comps, _holm_adjust([c.p_value for c in comps]), strict=True):
            comp.p_value_holm = adj_p
            comp.sign_holm = comp.sign if adj_p < alpha and comp.sign in ("+", "-") else "="


def compute_friedman_test(
    all_stats: dict[str, dict[str, ProblemAlgorithmStats]],
) -> FriedmanTestResult | None:
    """Compute omnibus Friedman chi-square and Iman-Davenport F-test (or Wilcoxon for k=2) across problems.

    Complete-case analysis: a problem is dropped when any compared algorithm has a NaN mean there.
    Returns None when fewer than 2 complete problems or 2 common algorithms remain.
    """
    if not all_stats:
        return None

    first_algos = list(next(iter(all_stats.values())).keys())
    algorithms = sorted(
        algo for algo in first_algos if all(algo in prob_dict for prob_dict in all_stats.values())
    )
    all_stats = {
        prob: prob_dict
        for prob, prob_dict in all_stats.items()
        if all(not math.isnan(prob_dict[algo].mean) for algo in algorithms)
    }
    n_problems = len(all_stats)
    k_algorithms = len(algorithms)
    if n_problems < 2 or k_algorithms < 2:
        return None

    samples = [[_oriented_mean(all_stats[prob][algo]) for prob in all_stats] for algo in algorithms]
    if k_algorithms == 2:
        x_means = np.asarray(samples[0], dtype=float)
        y_means = np.asarray(samples[1], dtype=float)
        if np.all(x_means == y_means):
            stat, p_val = 0.0, 1.0
        else:
            res = wilcoxon(x_means, y_means, zero_method="wilcox", alternative="two-sided")
            stat = float(res.statistic)
            p_val = float(res.pvalue)
        return FriedmanTestResult(
            chi2_f=stat,
            iman_davenport_ff=float("nan"),
            p_value_chi2=p_val,
            p_value_ff=p_val,
            n_problems=n_problems,
            k_algorithms=2,
        )

    res = friedmanchisquare(*samples)
    chi2_f = float(res.statistic)
    p_chi2 = float(res.pvalue)

    if math.isnan(chi2_f) or math.isnan(p_chi2):
        return FriedmanTestResult(
            chi2_f=0.0,
            iman_davenport_ff=0.0,
            p_value_chi2=1.0,
            p_value_ff=1.0,
            n_problems=n_problems,
            k_algorithms=k_algorithms,
        )

    denom = max(n_problems * (k_algorithms - 1) - chi2_f, 1e-12)
    ff = ((n_problems - 1) * chi2_f) / denom
    p_ff = float(f_dist.sf(ff, k_algorithms - 1, (k_algorithms - 1) * (n_problems - 1)))

    return FriedmanTestResult(
        chi2_f=chi2_f,
        iman_davenport_ff=ff,
        p_value_chi2=p_chi2,
        p_value_ff=p_ff,
        n_problems=n_problems,
        k_algorithms=k_algorithms,
    )


def _group_stats_by(
    all_stats: dict[str, dict[str, ProblemAlgorithmStats]],
    key_fn: Callable[[ProblemAlgorithmStats], _K],
) -> dict[_K, dict[str, dict[str, ProblemAlgorithmStats]]]:
    """Group problem-level stats dictionaries by a key extracted from each problem's first entry."""
    grouped: dict[_K, dict[str, dict[str, ProblemAlgorithmStats]]] = {}
    for prob_name, algo_dict in all_stats.items():
        if not algo_dict:
            continue
        key = key_fn(next(iter(algo_dict.values())))
        grouped.setdefault(key, {})[prob_name] = algo_dict
    return grouped


def compute_friedman_ranks_by_category(
    all_stats: dict[str, dict[str, ProblemAlgorithmStats]],
) -> dict[str, dict[str, float]]:
    """Compute Friedman average ranks grouped by problem_category."""
    if not all_stats:
        return {}
    by_cat = _group_stats_by(all_stats, lambda st: st.problem_category)
    return {str(cat): compute_friedman_ranks(cat_stats) for cat, cat_stats in by_cat.items()}


def compute_friedman_ranks_by_ndim(
    all_stats: dict[str, dict[str, ProblemAlgorithmStats]],
) -> dict[int, dict[str, float]]:
    """Compute Friedman average ranks grouped by problem dimension (ndim)."""
    if not all_stats:
        return {}
    by_dim = _group_stats_by(all_stats, lambda st: st.ndim)
    return {int(dim): compute_friedman_ranks(dim_stats) for dim, dim_stats in sorted(by_dim.items())}


def compute_friedman_test_by_ndim(
    all_stats: dict[str, dict[str, ProblemAlgorithmStats]],
) -> dict[int, FriedmanTestResult | None]:
    """Compute omnibus Friedman / Iman-Davenport test grouped by problem dimension (ndim)."""
    if not all_stats:
        return {}
    by_dim = _group_stats_by(all_stats, lambda st: st.ndim)
    return {int(dim): compute_friedman_test(dim_stats) for dim, dim_stats in sorted(by_dim.items())}


def compute_friedman_posthoc(
    all_stats: dict[str, dict[str, ProblemAlgorithmStats]],
    ref_algo: str,
    friedman_ranks: dict[str, float] | None = None,
    alpha: float = 0.05,
) -> list[dict[str, object]]:
    """Derrac et al. (2011) Friedman post-hoc z-test with Holm-Bonferroni vs ref_algo."""
    if not all_stats:
        return []
    first_algos = list(next(iter(all_stats.values())).keys())
    algorithms = sorted(
        algo for algo in first_algos if all(algo in prob_dict for prob_dict in all_stats.values())
    )
    n_problems = len(all_stats)
    k_algorithms = len(algorithms)
    if n_problems < 2 or k_algorithms < 3 or ref_algo not in algorithms:
        return []

    ranks = friedman_ranks if friedman_ranks is not None else compute_friedman_ranks(all_stats)
    if ref_algo not in ranks:
        return []

    se = max(math.sqrt(k_algorithms * (k_algorithms + 1) / (6.0 * n_problems)), 1e-12)
    r_ref = float(ranks[ref_algo])
    # (algorithm, rank, z, two-sided p) per non-reference algorithm
    entries: list[tuple[str, float, float, float]] = []
    for algo in algorithms:
        if algo == ref_algo or algo not in ranks:
            continue
        r_algo = float(ranks[algo])
        z = (r_algo - r_ref) / se
        entries.append((algo, r_algo, float(z), float(2.0 * norm.sf(abs(z)))))

    entries.sort(key=lambda e: e[3])
    adj_ps = _holm_adjust([e[3] for e in entries])
    return [
        {
            "algorithm": algo,
            "rank_algo": r_algo,
            "rank_ref": r_ref,
            "z": z,
            "p_value": p_val,
            "p_value_holm": adj_p,
            "significant": bool(adj_p < alpha),
        }
        for (algo, r_algo, z, p_val), adj_p in zip(entries, adj_ps, strict=True)
    ]
