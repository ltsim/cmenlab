"""CSV exporter for benchmark summary, Wilcoxon, and Friedman ranking metrics."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import TYPE_CHECKING, SupportsInt, cast

import pandas as pd

from cmenlab.reporting._meta import (
    DETAIL_COLUMNS,
    extra_value_keys,
    has_stop_reasons,
    ref_algorithm,
    stop_reasons_text,
)
from cmenlab.reporting._profiles import as_result_list, labelled

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cmenlab.benchmarking.runner import BenchmarkResult


def export_benchmark_to_csv(
    result: BenchmarkResult | Sequence[BenchmarkResult],
    output_dir: str | Path = "benchmark_csv",
) -> dict[str, Path]:
    """Export benchmark metrics to CSV tables in one flat ``output_dir``.

    Single results keep the original column layout; multi-profile sequences combine all profiles
    into each of the five CSVs with leading ``[Dim, ]Epoch, Pop_Size`` columns.
    """
    results = as_result_list(result)
    if not results:
        raise ValueError("Cannot export an empty result sequence")
    labelled(results)
    out_dir = Path(output_dir).resolve()
    return _write_tables(results, out_dir)


def _cell(value: object) -> object:
    """NaN (metric excluded, disabled or not applicable) is written as a blank cell."""
    return "" if isinstance(value, float) and math.isnan(value) else value


def _cells(row: Sequence[object]) -> list[object]:
    return [_cell(value) for value in row]


_CSV_HEADER_OVERRIDES = {
    "Success_Rate_%": "Success_Rate_pct",
    "Feas_Rate_%": "Feas_Rate_pct",
    "Mean_Time_s": "Runtime_s",
    "Exploration_%": "Mean_Exploration_pct",
    "Exploitation_%": "Mean_Exploitation_pct",
}


def _cfg_int(result: BenchmarkResult, key: str, default: int = 0) -> int:
    raw = result.config.get(key)
    return default if raw is None else int(cast("str | SupportsInt", raw))


def _result_dim(result: BenchmarkResult) -> int | str:
    raw = result.config.get("ndim")
    if raw is not None:
        return int(cast("str | SupportsInt", raw))
    dims = {st.ndim for algo_dict in result.stats.values() for st in algo_dict.values()}
    return next(iter(dims)) if len(dims) == 1 else ""


def _problem_dim(result: BenchmarkResult, problem_name: str) -> int | str:
    algo_dict = result.stats.get(problem_name)
    if algo_dict is not None and len(algo_dict) > 0:
        return int(next(iter(algo_dict.values())).ndim)
    return _result_dim(result)


def _write_tables(results: list[BenchmarkResult], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    multi = len(results) > 1
    return {
        "detailed_metrics": _write_detailed_metrics(results, out_dir / "detailed_metrics.csv", multi=multi),
        "friedman_rankings": _write_friedman(results, out_dir / "friedman_rankings.csv", multi=multi),
        "wilcoxon_analysis": _write_wilcoxon(results, out_dir / "wilcoxon_analysis.csv", multi=multi),
        "trial_results": _write_trials(results, out_dir / "trial_results.csv", multi=multi),
        "ecdf": _write_ecdf(results, out_dir / "ecdf.csv", multi=multi),
    }


def _write_detailed_metrics(results: list[BenchmarkResult], path: Path, *, multi: bool) -> Path:
    """Detailed metrics per (problem, algorithm); custom metrics are appended after the built-in columns."""
    extras = sorted({key for res in results for key in extra_value_keys(res)})
    stops = any(has_stop_reasons(res) for res in results)
    lead = ["Epoch", "Pop_Size"] if multi else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            _cells(
                [
                    *lead,
                    "Problem",
                    "Category",
                    "Dim",
                    "Algorithm",
                    *(_CSV_HEADER_OVERRIDES.get(header, header) for header, _ in DETAIL_COLUMNS),
                    *(["Stop_Reasons"] if stops else []),
                    "Friedman_Rank",
                    *extras,
                ]
            )
        )
        for res in results:
            algorithms = list(cast("list[str]", res.config.get("algorithms", [])))
            prefix = [_cfg_int(res, "epoch"), _cfg_int(res, "pop_size")] if multi else []
            for prob_name, algo_dict in res.stats.items():
                for algo in algorithms:
                    st = algo_dict.get(algo)
                    if st is None:
                        continue
                    writer.writerow(
                        _cells(
                            [
                                *prefix,
                                prob_name,
                                st.problem_category,
                                st.ndim,
                                algo,
                                *(getattr(st, attr) for _, attr in DETAIL_COLUMNS),
                                *([stop_reasons_text(st.stop_reasons)] if stops else []),
                                res.friedman_ranks.get(algo, ""),
                                *(st.values.get(key, "") for key in extras),  # noqa: PD011  # dict, not a DataFrame
                            ]
                        )
                    )
    return path


def _write_friedman(results: list[BenchmarkResult], path: Path, *, multi: bool) -> Path:
    """Friedman average rankings + omnibus test."""
    lead = ["Dim", "Epoch", "Pop_Size"] if multi else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(_cells([*lead, "Rank", "Algorithm", "Average_Rank"]))
        for res in results:
            prefix = [_result_dim(res), _cfg_int(res, "epoch"), _cfg_int(res, "pop_size")] if multi else []
            sorted_ranks = sorted(res.friedman_ranks.items(), key=lambda item: item[1])
            for pos, (algo, avg_r) in enumerate(sorted_ranks, start=1):
                writer.writerow(_cells([*prefix, pos, algo, round(avg_r, 6)]))
        omnibus = [(res, res.friedman_test) for res in results if res.friedman_test is not None]
        if omnibus:
            writer.writerow([])
            writer.writerow(_cells([*lead, "Friedman_Omnibus_Metric", "Value"]))
            for res, ft in omnibus:
                prefix = (
                    [_result_dim(res), _cfg_int(res, "epoch"), _cfg_int(res, "pop_size")] if multi else []
                )
                for name, val in (
                    ("Chi2_F", ft.chi2_f),
                    ("p_Value_Chi2", ft.p_value_chi2),
                    ("Iman_Davenport_FF", ft.iman_davenport_ff),
                    ("p_Value_FF", ft.p_value_ff),
                    ("N_Problems", ft.n_problems),
                    ("K_Algorithms", ft.k_algorithms),
                ):
                    writer.writerow(_cells([*prefix, name, val]))
    return path


def _write_wilcoxon(results: list[BenchmarkResult], path: Path, *, multi: bool) -> Path:
    """Pairwise Wilcoxon comparisons against the reference algorithm."""
    lead = ["Dim", "Epoch", "Pop_Size"] if multi else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            _cells(
                [
                    *lead,
                    "Problem",
                    "Target_Algorithm",
                    "Baseline_Algorithm",
                    "Target_Mean",
                    "Baseline_Mean",
                    "Mean_Diff",
                    "Improvement_pct",
                    "U_Statistic",
                    "Z_Score",
                    "p_Value",
                    "Effect_Size_r",
                    "Outcome",
                    "p_Value_Holm",
                    "Outcome_Holm",
                ]
            )
        )
        for res in results:
            ref_algo = ref_algorithm(res)
            epoch_pop = [_cfg_int(res, "epoch"), _cfg_int(res, "pop_size")] if multi else []
            for algo_dict in res.wilcoxon_results.values():
                for algo_name, comp in algo_dict.items():
                    if algo_name == ref_algo:
                        continue
                    prefix = [_problem_dim(res, comp.problem_name), *epoch_pop] if multi else []
                    writer.writerow(
                        _cells(
                            [
                                *prefix,
                                comp.problem_name,
                                comp.target_algorithm,
                                comp.baseline_algorithm,
                                comp.target_mean,
                                comp.baseline_mean,
                                comp.mean_diff,
                                comp.improvement_pct,
                                comp.statistic,
                                comp.z_score,
                                comp.p_value,
                                comp.effect_size_r,
                                comp.sign,
                                comp.p_value_holm,
                                comp.sign_holm,
                            ]
                        )
                    )
    return path


def _write_trials(results: list[BenchmarkResult], path: Path, *, multi: bool) -> Path:
    """Per-trial results; ``Constraint_Violation`` and ``Feasible`` are blank for unconstrained problems."""
    lead = ["Epoch", "Pop_Size"] if multi else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            _cells(
                [
                    *lead,
                    "Problem",
                    "Category",
                    "Dim",
                    "Algorithm",
                    "Trial_Index",
                    "Seed",
                    "Fitness",
                    "Runtime_s",
                    "NFE",
                    "Constraint_Violation",
                    "Feasible",
                ]
            )
        )
        for res in results:
            algorithms = list(cast("list[str]", res.config.get("algorithms", [])))
            seed_base = _cfg_int(res, "seed_base", 42)
            raw_tol = res.config.get("feas_tol")
            feas_tol = float(raw_tol) if isinstance(raw_tol, (int, float)) else 1e-6
            prefix = [_cfg_int(res, "epoch"), _cfg_int(res, "pop_size")] if multi else []
            for prob_name, algo_dict in res.stats.items():
                for algo in algorithms:
                    st = algo_dict.get(algo)
                    if st is None:
                        continue
                    for idx, fit in enumerate(st.trials_fitness):
                        cv = st.trials_cv[idx] if idx < len(st.trials_cv) else math.nan
                        feasible = "" if math.isnan(cv) else int(cv <= feas_tol)
                        runtime = st.trials_time_s[idx] if idx < len(st.trials_time_s) else ""
                        nfe = st.trials_nfe[idx] if idx < len(st.trials_nfe) else ""
                        writer.writerow(
                            _cells(
                                [
                                    *prefix,
                                    prob_name,
                                    st.problem_category,
                                    st.ndim,
                                    algo,
                                    idx,
                                    seed_base + idx,
                                    fit,
                                    runtime,
                                    nfe,
                                    cv,
                                    feasible,
                                ]
                            )
                        )
    return path


def _write_ecdf(results: list[BenchmarkResult], path: Path, *, multi: bool) -> Path:
    """Empirical cumulative distribution function (NFE vs fraction of targets reached) per algorithm."""
    from cmenlab.frames import ecdf_frame  # noqa: PLC0415  # frames imports reporting._meta

    if not multi:
        df = ecdf_frame(results[0])
        df[["algorithm", "nfe", "ecdf"]].rename(
            columns={"algorithm": "Algorithm", "nfe": "NFE", "ecdf": "ECDF"}
        ).to_csv(path, index=False)
        return path

    frames: list[pd.DataFrame] = []
    for res in results:
        df = ecdf_frame(res)[["algorithm", "nfe", "ecdf"]].rename(
            columns={"algorithm": "Algorithm", "nfe": "NFE", "ecdf": "ECDF"}
        )
        if df.empty:
            continue
        df.insert(0, "Pop_Size", _cfg_int(res, "pop_size"))
        df.insert(0, "Epoch", _cfg_int(res, "epoch"))
        df.insert(0, "Dim", _result_dim(res))
        frames.append(df)
    out_df = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["Dim", "Epoch", "Pop_Size", "Algorithm", "NFE", "ECDF"])
    )
    out_df.to_csv(path, index=False)
    return path
