"""CSV exporter for benchmark summary, Wilcoxon, and Friedman ranking metrics."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pandas as pd

from cmenlab.reporting._meta import (
    DETAIL_COLUMNS,
    cfg_int,
    extra_value_keys,
    has_stop_reasons,
    ref_algorithm,
    result_dim,
    stop_reasons_text,
)
from cmenlab.reporting._profiles import as_result_list, labelled

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cmenlab.benchmarking.runner import BenchmarkResult


def export_benchmark_to_csv(
    result: BenchmarkResult | Sequence[BenchmarkResult] | str | Path,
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


_CSV_HEADER_OVERRIDES = {
    "Success_Rate_%": "Success_Rate_pct",
    "Feas_Rate_%": "Feas_Rate_pct",
    "Mean_Time_s": "Runtime_s",
    "Exploration_%": "Mean_Exploration_pct",
    "Exploitation_%": "Mean_Exploitation_pct",
}


def _problem_dim(result: BenchmarkResult, problem_name: str) -> int | str:
    algo_dict = result.stats.get(problem_name)
    if algo_dict is not None and len(algo_dict) > 0:
        return int(next(iter(algo_dict.values())).ndim)
    return result_dim(result)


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
    columns = [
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
    rows: list[list[object]] = []
    for res in results:
        algorithms = list(cast("list[str]", res.config.get("algorithms", [])))
        prefix = [cfg_int(res.config, "epoch"), cfg_int(res.config, "pop_size")] if multi else []
        for prob_name, algo_dict in res.stats.items():
            for algo in algorithms:
                st = algo_dict.get(algo)
                if st is None:
                    continue
                rows.append(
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
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, na_rep="")
    return path


def _write_friedman(results: list[BenchmarkResult], path: Path, *, multi: bool) -> Path:
    """Friedman average rankings + omnibus test."""
    lead = ["Dim", "Epoch", "Pop_Size"] if multi else []
    rank_rows: list[list[object]] = []
    omni_rows: list[list[object]] = []
    for res in results:
        prefix = (
            [result_dim(res), cfg_int(res.config, "epoch"), cfg_int(res.config, "pop_size")] if multi else []
        )
        sorted_ranks = sorted(res.friedman_ranks.items(), key=lambda item: item[1])
        for pos, (algo, avg_r) in enumerate(sorted_ranks, start=1):
            rank_rows.append([*prefix, pos, algo, round(avg_r, 6)])
        if (ft := res.friedman_test) is not None:
            for name, val in (
                ("Chi2_F", ft.chi2_f),
                ("p_Value_Chi2", ft.p_value_chi2),
                ("Iman_Davenport_FF", ft.iman_davenport_ff),
                ("p_Value_FF", ft.p_value_ff),
                ("N_Problems", ft.n_problems),
                ("K_Algorithms", ft.k_algorithms),
            ):
                omni_rows.append([*prefix, name, val])
    with path.open("w", newline="", encoding="utf-8") as f:
        pd.DataFrame(rank_rows, columns=[*lead, "Rank", "Algorithm", "Average_Rank"]).to_csv(
            f, index=False, na_rep=""
        )
        if omni_rows:
            f.write("\n")
            pd.DataFrame(omni_rows, columns=[*lead, "Friedman_Omnibus_Metric", "Value"]).to_csv(
                f, index=False, na_rep=""
            )
    return path


def _write_wilcoxon(results: list[BenchmarkResult], path: Path, *, multi: bool) -> Path:
    """Pairwise Wilcoxon comparisons against the reference algorithm."""
    lead = ["Dim", "Epoch", "Pop_Size"] if multi else []
    columns = [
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
    rows: list[list[object]] = []
    for res in results:
        ref_algo = ref_algorithm(res)
        epoch_pop = [cfg_int(res.config, "epoch"), cfg_int(res.config, "pop_size")] if multi else []
        for algo_dict in res.wilcoxon_results.values():
            for algo_name, comp in algo_dict.items():
                if algo_name == ref_algo:
                    continue
                prefix = [_problem_dim(res, comp.problem_name), *epoch_pop] if multi else []
                rows.append(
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
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, na_rep="")
    return path


def _write_trials(results: list[BenchmarkResult], path: Path, *, multi: bool) -> Path:
    """Per-trial results; ``Constraint_Violation`` and ``Feasible`` are blank for unconstrained problems."""
    lead = ["Epoch", "Pop_Size"] if multi else []
    columns = [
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
    rows: list[list[object]] = []
    for res in results:
        algorithms = list(cast("list[str]", res.config.get("algorithms", [])))
        seed_base = cfg_int(res.config, "seed_base", 42)
        raw_tol = res.config.get("feas_tol")
        feas_tol = float(raw_tol) if isinstance(raw_tol, (int, float)) else 1e-6
        prefix = [cfg_int(res.config, "epoch"), cfg_int(res.config, "pop_size")] if multi else []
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
                    rows.append(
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
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, na_rep="")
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
        df.insert(0, "Pop_Size", cfg_int(res.config, "pop_size"))
        df.insert(0, "Epoch", cfg_int(res.config, "epoch"))
        df.insert(0, "Dim", result_dim(res))
        frames.append(df)
    out_df = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["Dim", "Epoch", "Pop_Size", "Algorithm", "NFE", "ECDF"])
    )
    out_df.to_csv(path, index=False)
    return path
