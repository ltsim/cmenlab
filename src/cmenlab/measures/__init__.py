"""Metrics API: default per-cell metrics, `@metric` / `@metrics` extension, and inference tests."""

from cmenlab.measures.base import (
    Metric,
    MetricContext,
    ProblemAlgorithmStats,
    ScalarMetric,
    TrialRecord,
)
from cmenlab.measures.inference import (
    FriedmanTestResult,
    WilcoxonComparison,
    apply_holm_bonferroni,
    compute_friedman_posthoc,
    compute_friedman_ranks,
    compute_friedman_ranks_by_category,
    compute_friedman_ranks_by_ndim,
    compute_friedman_test,
    compute_friedman_test_by_ndim,
    compute_wilcoxon_test,
)
from cmenlab.measures.registry import DEFAULT_METRICS, MetricSet, metric, metrics

__all__ = [
    "DEFAULT_METRICS",
    "FriedmanTestResult",
    "Metric",
    "MetricContext",
    "MetricSet",
    "ProblemAlgorithmStats",
    "ScalarMetric",
    "TrialRecord",
    "WilcoxonComparison",
    "apply_holm_bonferroni",
    "compute_friedman_posthoc",
    "compute_friedman_ranks",
    "compute_friedman_ranks_by_category",
    "compute_friedman_ranks_by_ndim",
    "compute_friedman_test",
    "compute_friedman_test_by_ndim",
    "compute_wilcoxon_test",
    "metric",
    "metrics",
]
