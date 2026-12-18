"""Run metadata shared by every exporter: reference algorithm, git state, package versions."""

from __future__ import annotations

import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, SupportsInt, cast

from cmenlab.measures.dynamics import STOP_VALUE_PREFIX
from cmenlab.measures.registry import DEFAULT_METRICS

if TYPE_CHECKING:
    from collections.abc import Mapping

    from cmenlab.benchmarking.runner import BenchmarkResult

# Shared 26 scalar metric columns between CSV (detailed_metrics.csv) and Excel (Detailed Metrics).
DETAIL_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Best", "best"),
    ("Worst", "worst"),
    ("Mean", "mean"),
    ("Median", "median"),
    ("Std", "std"),
    ("IQR", "iqr"),
    ("Err_Best", "err_best"),
    ("Err_Mean", "err_mean"),
    ("Err_Median", "err_median"),
    ("Err_Std", "err_std"),
    ("Success_Rate_%", "success_rate_pct"),
    ("AUC_Norm", "auc_norm"),
    ("ECDF_AUC", "ecdf_auc"),
    ("NFE_to_Target", "nfe_to_target"),
    ("ERT", "ert"),
    ("Pop_Std_Final", "pop_std_final"),
    ("X_Err_Mean", "x_err_mean"),
    ("Feas_Rate_%", "feas_rate_pct"),
    ("Mean_CV", "mean_cv"),
    ("Mean_Time_s", "mean_time_s"),
    ("Mean_NFE", "mean_nfe"),
    ("Mean_Diversity", "mean_diversity"),
    ("Final_Diversity", "final_diversity"),
    ("Exploration_%", "mean_exploration_pct"),
    ("Exploitation_%", "mean_exploitation_pct"),
    ("Stagnation_Epochs", "stagnation_epochs"),
)


def cfg_int(cfg: Mapping[str, object], key: str, default: int = 0) -> int:
    """Read an integer config field, falling back to ``default`` when absent or ``None``."""
    raw = cfg.get(key)
    return default if raw is None else int(cast("str | SupportsInt", raw))


def result_dim(result: BenchmarkResult) -> int | str:
    """Single problem dimension for ``result``: config ``ndim``, else unique stats ``ndim``, else ``""``."""
    if (raw := result.config.get("ndim")) is not None:
        return int(cast("str | SupportsInt", raw))
    dims = {st.ndim for algo_dict in result.stats.values() for st in algo_dict.values()}
    return next(iter(dims)) if len(dims) == 1 else ""


def ref_algorithm(result: BenchmarkResult) -> str:
    """Reference algorithm: config ``ref_algo`` / ``reference_algorithm``, else the first algorithm."""
    cfg = result.config
    algos = list(cast("list[str]", cfg.get("algorithms", [])))
    return str(cfg.get("ref_algo") or cfg.get("reference_algorithm") or (algos[0] if algos else ""))


def extra_value_keys(result: BenchmarkResult) -> list[str]:
    """Metric keys present in any cell's ``values`` that are not built-in columns, sorted by name.

    Stop-reason counts (``stop_*`` keys) are rendered as the ``Stop_Reasons`` column instead.
    """
    builtin = {m.name for m in DEFAULT_METRICS}
    found = {key for algo_dict in result.stats.values() for st in algo_dict.values() for key in st.values}
    return sorted(key for key in found - builtin if not key.startswith(STOP_VALUE_PREFIX))


def has_stop_reasons(result: BenchmarkResult) -> bool:
    """True when some cell recorded at least one trial stop reason (adds the Stop_Reasons column)."""
    return any(st.stop_reasons for algo_dict in result.stats.values() for st in algo_dict.values())


def stop_reasons_text(counts: dict[str, int]) -> str:
    """Stop-reason counts as ``"fe:3;epoch:1"`` (sorted by reason); empty string when there are none."""
    return ";".join(f"{reason}:{count}" for reason, count in sorted(counts.items()))


def pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def _git(*args: str) -> str:
    # Fixed git argv, no shell: the arguments are literals supplied by this module.
    return subprocess.check_output(  # noqa: S603
        ["git", *args],  # noqa: S607
        cwd=Path(__file__).resolve().parent,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=2,
    ).strip()


def git_sha() -> str:
    try:
        return _git("rev-parse", "--short", "HEAD") or "unknown"
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def git_dirty() -> str:
    try:
        return str(bool(_git("status", "--porcelain")))
    except (subprocess.SubprocessError, OSError):
        return "unknown"
