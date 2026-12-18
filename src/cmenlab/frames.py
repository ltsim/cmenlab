"""pandas views of benchmark results: tidy DataFrames for analysis, plotting and custom export."""

from __future__ import annotations

import math
from dataclasses import fields
from typing import TYPE_CHECKING, cast

import pandas as pd

from cmenlab.measures.base import MetricContext, ProblemAlgorithmStats, TrialRecord
from cmenlab.measures.cost import _resolve_nfe_grid, ecdf_curve
from cmenlab.reporting._meta import cfg_int, extra_value_keys, stop_reasons_text
from cmenlab.reporting._profiles import as_result_list

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import numpy as np

    from cmenlab.benchmarking.runner import BenchmarkResult


# Per-cell scalars only: trajectories, raw trial lists and the `values` dict are not columns.
_SCALARS = [
    f.name
    for f in fields(ProblemAlgorithmStats)
    if f.name not in {"problem_name", "algorithm_name", "values", "stop_reasons"}
    and not f.name.startswith(("trials_", "mean_convergence", "mean_nfe_trajectory"))
    and not f.name.endswith("_trajectory")
]


def _has_multi_dims(results: list[BenchmarkResult]) -> bool:
    return len({res.config.get("ndim") for res in results if res.config.get("ndim") is not None}) > 1


def _prepend_profile_cols(
    frame: pd.DataFrame, res: BenchmarkResult, *, include_ndim: bool, epoch_col: str = "epoch"
) -> pd.DataFrame:
    if include_ndim:
        if res.config.get("ndim") is not None:
            frame["ndim"] = cfg_int(res.config, "ndim")
        elif "ndim" not in frame.columns:
            frame["ndim"] = float("nan")
    frame.insert(0, "pop_size", cfg_int(res.config, "pop_size"))
    frame.insert(0, epoch_col, cfg_int(res.config, "epoch"))
    return frame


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


def _single_trials_frame(result: BenchmarkResult) -> pd.DataFrame:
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


def trials_frame(result: BenchmarkResult | Sequence[BenchmarkResult] | str | Path) -> pd.DataFrame:
    """One row per independent trial: ``problem, algorithm, trial, seed, fitness, time_s, nfe``."""
    results = as_result_list(result)
    if not results:
        return pd.DataFrame()
    if len(results) == 1:
        return _single_trials_frame(results[0])
    include_ndim = _has_multi_dims(results)
    parts = [
        _prepend_profile_cols(frame, res, include_ndim=include_ndim)
        for res in results
        if not (frame := _single_trials_frame(res)).empty
    ]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def ranks_series(result: BenchmarkResult | Sequence[BenchmarkResult] | str | Path) -> pd.Series[float]:
    """Friedman average ranks, best (lowest) first, named ``friedman_rank``."""
    results = as_result_list(result)
    if not results:
        return cast("pd.Series[float]", pd.Series(name="friedman_rank", dtype=float))
    if len(results) == 1:
        return pd.Series(results[0].friedman_ranks, name="friedman_rank", dtype=float).sort_values()
    include_ndim = _has_multi_dims(results)
    keys: list[tuple[object, ...]] = []
    vals: list[float] = []
    for res in results:
        ep = cfg_int(res.config, "epoch")
        pop = cfg_int(res.config, "pop_size")
        raw_dim = res.config.get("ndim")
        dim: int | float = cfg_int(res.config, "ndim") if raw_dim is not None else float("nan")
        for algo, rank in sorted(res.friedman_ranks.items(), key=lambda kv: kv[1]):
            keys.append((dim, ep, pop, algo) if include_ndim else (ep, pop, algo))
            vals.append(float(rank))
    if not keys:
        return cast("pd.Series[float]", pd.Series(name="friedman_rank", dtype=float))
    names = ["ndim", "epoch", "pop_size", "algorithm"] if include_ndim else ["epoch", "pop_size", "algorithm"]
    return pd.Series(
        vals,
        index=pd.MultiIndex.from_tuples(keys, names=names),
        name="friedman_rank",
        dtype=float,
    )


def _single_convergence_frame(result: BenchmarkResult) -> pd.DataFrame:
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


def convergence_frame(result: BenchmarkResult | Sequence[BenchmarkResult] | str | Path) -> pd.DataFrame:
    """Mean best-fitness trajectory: ``problem, algorithm, epoch, nfe, mean_best_fitness, diversity``."""
    results = as_result_list(result)
    if not results:
        return pd.DataFrame()
    if len(results) == 1:
        return _single_convergence_frame(results[0])
    include_ndim = _has_multi_dims(results)
    parts = [
        _prepend_profile_cols(frame, res, include_ndim=include_ndim, epoch_col="budget_epoch")
        for res in results
        if not (frame := _single_convergence_frame(res)).empty
    ]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _single_ecdf_frame(
    result: BenchmarkResult,
    *,
    targets: Sequence[float] | np.ndarray | None = None,
    nfe_grid: Sequence[float] | np.ndarray | None = None,
    by_problem: bool = False,
) -> pd.DataFrame:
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
        parts.append(pd.DataFrame({"problem": prob, "algorithm": algo, "nfe": grid, "ecdf": ecdf_vals}))

    if not parts:
        return pd.DataFrame(columns=cols)
    frame = pd.concat(parts, ignore_index=True)
    if by_problem:
        return frame
    return (
        frame[["algorithm", "nfe", "ecdf"]].groupby(["algorithm", "nfe"], sort=False, as_index=False).mean()
    )


def ecdf_frame(
    result: BenchmarkResult | Sequence[BenchmarkResult] | str | Path,
    *,
    targets: Sequence[float] | np.ndarray | None = None,
    nfe_grid: Sequence[float] | np.ndarray | None = None,
    by_problem: bool = False,
) -> pd.DataFrame:
    """ECDF over NFE per ``(problem, algorithm)`` or averaged across valid problems."""
    cols = ["problem", "algorithm", "nfe", "ecdf"] if by_problem else ["algorithm", "nfe", "ecdf"]
    results = as_result_list(result)
    if not results:
        return pd.DataFrame(columns=cols)
    if len(results) == 1:
        return _single_ecdf_frame(results[0], targets=targets, nfe_grid=nfe_grid, by_problem=by_problem)
    include_ndim = _has_multi_dims(results)
    parts = [
        _prepend_profile_cols(frame, res, include_ndim=include_ndim)
        for res in results
        if not (
            frame := _single_ecdf_frame(res, targets=targets, nfe_grid=nfe_grid, by_problem=by_problem)
        ).empty
    ]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def to_dataframe(result: BenchmarkResult | Sequence[BenchmarkResult] | str | Path) -> pd.DataFrame:
    """`stats_frame` of a result, or of several profile results with ``[ndim, ]epoch, pop_size`` levels."""
    results = as_result_list(result)
    if not results:
        return pd.DataFrame()
    if len(results) == 1:
        return stats_frame(results[0])
    include_ndim = _has_multi_dims(results)
    parts = [
        _prepend_profile_cols(frame, res, include_ndim=include_ndim)
        for res in results
        if not (frame := stats_frame(res).reset_index()).empty
    ]
    if not parts:
        return pd.DataFrame()
    index_cols = (
        ["ndim", "epoch", "pop_size", "problem", "algorithm"]
        if include_ndim
        else ["epoch", "pop_size", "problem", "algorithm"]
    )
    return pd.concat(parts, ignore_index=True).set_index(index_cols)


__all__ = ["convergence_frame", "ecdf_frame", "ranks_series", "stats_frame", "to_dataframe", "trials_frame"]
