"""pandas views of benchmark results: tidy DataFrames for analysis, plotting and custom export."""

from __future__ import annotations

import math
from dataclasses import fields
from typing import TYPE_CHECKING, SupportsInt, cast

import pandas as pd

from cmenlab.benchmarking.runner import BenchmarkResult
from cmenlab.measures.base import MetricContext, ProblemAlgorithmStats, TrialRecord
from cmenlab.measures.cost import _resolve_nfe_grid, ecdf_curve
from cmenlab.reporting._meta import extra_value_keys, stop_reasons_text

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np


# Per-cell scalars only: trajectories, raw trial lists and the `values` dict are not columns.
_SCALARS = [
    f.name
    for f in fields(ProblemAlgorithmStats)
    if f.name not in {"problem_name", "algorithm_name", "values", "stop_reasons"}
    and not f.name.startswith(("trials_", "mean_convergence", "mean_nfe_trajectory"))
    and not f.name.endswith("_trajectory")
]


def stats_frame(result: BenchmarkResult) -> pd.DataFrame:
    """One row per (problem, algorithm): every scalar statistic, custom metrics and the Friedman rank.

    Index is ``(problem, algorithm)``; metrics that were not computed are NaN. ``stop_reasons`` is the
    ``reason:count`` string (e.g. ``"fe:3"``) and ``wilcoxon_p`` / ``wilcoxon_sign`` compare against the
    reference algorithm (the reference row itself is NaN).
    """
    extras = extra_value_keys(result)
    rows: list[dict[str, object]] = []
    for prob, by_algo in result.stats.items():
        for algo, st in by_algo.items():
            comp = result.wilcoxon_results.get(prob, {}).get(algo)
            row: dict[str, object] = {"problem": prob, "algorithm": algo}
            row.update({name: getattr(st, name) for name in _SCALARS})
            row.update({key: st.values.get(key, float("nan")) for key in extras})  # noqa: PD011  # dict, not a DataFrame
            row["stop_reasons"] = stop_reasons_text(st.stop_reasons)
            row["friedman_rank"] = result.friedman_ranks.get(algo, float("nan"))
            row["wilcoxon_p"] = getattr(comp, "p_value", float("nan"))
            row["wilcoxon_sign"] = getattr(comp, "sign", None)
            rows.append(row)
    return pd.DataFrame(rows).set_index(["problem", "algorithm"]) if rows else pd.DataFrame()


def trials_frame(result: BenchmarkResult) -> pd.DataFrame:
    """One row per independent trial: ``problem, algorithm, trial, seed, fitness, time_s, nfe``."""
    seed_base = result.config.get("seed_base", 42)
    base = int(seed_base) if isinstance(seed_base, int | float) else 42
    rows = [
        {
            "problem": prob,
            "algorithm": algo,
            "trial": i,
            "seed": base + i,
            "fitness": fit,
            "time_s": st.trials_time_s[i] if i < len(st.trials_time_s) else float("nan"),
            "nfe": st.trials_nfe[i] if i < len(st.trials_nfe) else float("nan"),
        }
        for prob, by_algo in result.stats.items()
        for algo, st in by_algo.items()
        for i, fit in enumerate(st.trials_fitness)
    ]
    return pd.DataFrame(rows)


def ranks_series(result: BenchmarkResult) -> pd.Series[float]:
    """Friedman average ranks, best (lowest) first, named ``friedman_rank``."""
    return pd.Series(result.friedman_ranks, name="friedman_rank", dtype=float).sort_values()


def convergence_frame(result: BenchmarkResult) -> pd.DataFrame:
    """Mean best-fitness trajectory: ``problem, algorithm, epoch, nfe, mean_best_fitness, diversity``."""
    frames = []
    for prob, by_algo in result.stats.items():
        for algo, st in by_algo.items():
            n = len(st.mean_convergence)
            frames.append(
                pd.DataFrame(
                    {
                        "problem": prob,
                        "algorithm": algo,
                        "epoch": range(1, n + 1),
                        "nfe": pd.Series(st.mean_nfe_trajectory[:n], dtype=float).reindex(range(n)),
                        "mean_best_fitness": st.mean_convergence,
                        "diversity": pd.Series(st.diversity_trajectory[:n], dtype=float).reindex(range(n)),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def ecdf_frame(
    result: BenchmarkResult,
    *,
    targets: Sequence[float] | np.ndarray | None = None,
    nfe_grid: Sequence[float] | np.ndarray | None = None,
    by_problem: bool = False,
) -> pd.DataFrame:
    """ECDF over NFE per ``(problem, algorithm)`` or averaged across valid problems."""
    cols = ["problem", "algorithm", "nfe", "ecdf"] if by_problem else ["algorithm", "nfe", "ecdf"]
    raw_pop = result.config.get("pop_size")
    init_nfe = (
        float(raw_pop)
        if isinstance(raw_pop, int | float)
        and not isinstance(raw_pop, bool)
        and math.isfinite(raw_pop)
        and raw_pop > 0
        else 0.0
    )

    cells: list[tuple[str, str, ProblemAlgorithmStats, list[TrialRecord]]] = []
    all_trials: list[TrialRecord] = []
    for prob, by_algo in result.stats.items():
        for algo, st in by_algo.items():
            if not math.isfinite(st.f_global) or not st.trials_fitness:
                continue
            trials = [
                TrialRecord(
                    fitness=float(fit),
                    nfe=int(st.trials_nfe[i]) if i < len(st.trials_nfe) else 0,
                    convergence=st.trials_convergence[i] if i < len(st.trials_convergence) else [],
                    nfe_trajectory=st.trials_nfe_trajectory[i] if i < len(st.trials_nfe_trajectory) else [],
                    init=(float(st.trials_init_best[i]), init_nfe)
                    if i < len(st.trials_init_best) and math.isfinite(st.trials_init_best[i])
                    else None,
                )
                for i, fit in enumerate(st.trials_fitness)
            ]
            cells.append((prob, algo, st, trials))
            all_trials.extend(trials)

    if not cells:
        return pd.DataFrame(columns=cols)

    shared_grid = _resolve_nfe_grid(all_trials, nfe_grid)
    if shared_grid.size == 0:
        return pd.DataFrame(columns=cols)

    parts: list[pd.DataFrame] = []
    for prob, algo, st, trials in cells:
        ctx = MetricContext(f_global=st.f_global, maximize=st.maximize)
        curve = ecdf_curve(trials, ctx, targets=targets, nfe_grid=shared_grid)
        if curve is None:
            continue
        grid, ecdf_vals = curve
        parts.append(
            pd.DataFrame({"problem": prob, "algorithm": algo, "nfe": grid, "ecdf": ecdf_vals})
        )

    if not parts:
        return pd.DataFrame(columns=cols)
    frame = pd.concat(parts, ignore_index=True)
    if by_problem:
        return frame
    return (
        frame[["algorithm", "nfe", "ecdf"]]
        .groupby(["algorithm", "nfe"], sort=False, as_index=False)
        .mean()
    )


def to_dataframe(result: BenchmarkResult | Sequence[BenchmarkResult]) -> pd.DataFrame:
    """`stats_frame` of a result, or of several profile results with ``[ndim, ]epoch, pop_size`` levels."""
    if isinstance(result, BenchmarkResult):
        return stats_frame(result)
    ndims = {res.config.get("ndim") for res in result if res.config.get("ndim") is not None}
    include_ndim = len(ndims) > 1
    parts = []
    for res in result:
        frame = stats_frame(res).reset_index()
        if frame.empty:
            continue
        frame.insert(0, "pop_size", int(cast("str | SupportsInt", res.config.get("pop_size"))))
        frame.insert(0, "epoch", int(cast("str | SupportsInt", res.config.get("epoch"))))
        if include_ndim:
            raw_ndim = res.config.get("ndim")
            if raw_ndim is not None:
                frame["ndim"] = int(cast("str | SupportsInt", raw_ndim))
            elif "ndim" not in frame.columns:
                frame["ndim"] = float("nan")
        parts.append(frame)
    if not parts:
        return pd.DataFrame()
    index_cols = (
        ["ndim", "epoch", "pop_size", "problem", "algorithm"]
        if include_ndim
        else ["epoch", "pop_size", "problem", "algorithm"]
    )
    return pd.concat(parts, ignore_index=True).set_index(index_cols)


__all__ = ["convergence_frame", "ecdf_frame", "ranks_series", "stats_frame", "to_dataframe", "trials_frame"]
