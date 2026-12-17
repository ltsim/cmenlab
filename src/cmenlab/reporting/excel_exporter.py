"""Excel workbook assembler: runs each worksheet writer, then fits column widths.

``export_benchmark_to_excel`` writes everything into one workbook; ``export_benchmark_report`` splits it into
a small ``summary.xlsx``, a ``details.xlsx`` and one convergence CSV per problem.
"""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias, cast, get_args

import numpy as np
import openpyxl
from openpyxl.formatting.rule import FormulaRule
from openpyxl.utils import get_column_letter

from cmenlab.benchmarking.metrics import (
    WilcoxonComparison,
    compute_friedman_posthoc,
    compute_friedman_ranks_by_category,
    compute_friedman_ranks_by_ndim,
    compute_friedman_test_by_ndim,
)
from cmenlab.reporting._meta import (
    DETAIL_COLUMNS,
    extra_value_keys,
    has_stop_reasons,
    ref_algorithm,
    stop_reasons_text,
)
from cmenlab.reporting._profiles import as_result_list, labelled
from cmenlab.reporting.sheets import charts as charts_sheet
from cmenlab.reporting.sheets import convergence, details, info, rankings, summary, wilcoxon
from cmenlab.reporting.sheets.charts import CHART_KINDS, ChartKind
from cmenlab.reporting.sheets.styles import (
    BOLD,
    BORDER,
    CENTER,
    FILL_SUB,
    FOOTNOTE,
    LEFT,
    NOTE,
    REGULAR,
    RIGHT,
    TITLE,
    WRAP,
    Highlight,
    add_table,
    best_style,
    sanitize,
    style_body,
    style_header,
)

if TYPE_CHECKING:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment
    from openpyxl.worksheet.worksheet import Worksheet

    from cmenlab.benchmarking.metrics import FriedmanTestResult, ProblemAlgorithmStats
    from cmenlab.benchmarking.runner import BenchmarkResult

_PREFIX_HEADERS = ["Profile", "Dim", "Epoch", "Pop_Size"]
_PREFIX_ALIGNS = [LEFT, CENTER, CENTER, CENTER]
_PREFIX_FMTS: list[str | None] = [None, "#,##0", "#,##0", "#,##0"]


def _text_width(value: object) -> int:
    """Displayed length: floats and formulas are formatted by Excel, not shown as stored."""
    if isinstance(value, float) or (isinstance(value, str) and value.startswith("=")):
        return 10
    return len(str(value or ""))


def _fit_columns(wb: Workbook, skip_rows: dict[str, set[int]]) -> None:
    """Width = longest of the first 500 cells per column, clamped to [12, 45]."""
    for ws in wb.worksheets:
        skip = skip_rows.get(ws.title, set())
        for col in ws.columns:
            longest = max(
                (_text_width(c.value) for c in col[:500] if c.row not in skip),
                default=0,
            )
            ws.column_dimensions[get_column_letter(col[0].column)].width = min(max(longest + 3, 12), 45)


_SheetWriter: TypeAlias = "Callable[[Workbook, BenchmarkResult, str], set[int]]"
_MultiSheetWriter: TypeAlias = "Callable[[Workbook, list[tuple[str, BenchmarkResult]], str], set[int]]"


def _save(
    result: BenchmarkResult, out_file: Path, writers: Sequence[_SheetWriter], charts: tuple[ChartKind, ...]
) -> Path:
    """Run ``writers`` into a new workbook, fit the columns, add the charts and save it."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    ref = ref_algorithm(result)
    skip_rows: dict[str, set[int]] = {}
    for write in writers:
        before = len(wb.sheetnames)
        skip = write(wb, result, ref)
        skip_rows[wb.sheetnames[before]] = skip
    _fit_columns(wb, skip_rows)
    charts_sheet.write(wb, len(result.friedman_ranks), charts, result=result)
    if "Benchmark Info" in wb.sheetnames:
        wb["Benchmark Info"].column_dimensions["B"].width = info.INFO_VALUE_WIDTH
    wb.save(out_file)
    return out_file


def _save_multi(
    pairs: list[tuple[str, BenchmarkResult]],
    out_file: Path,
    writers: Sequence[_MultiSheetWriter],
) -> Path:
    """Run multi-profile ``writers`` into one consolidated workbook, fit columns and save."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    ref = ref_algorithm(pairs[0][1])
    skip_rows: dict[str, set[int]] = {}
    for write in writers:
        before = len(wb.sheetnames)
        skip = write(wb, pairs, ref)
        skip_rows[wb.sheetnames[before]] = skip
    _fit_columns(wb, skip_rows)
    if "Benchmark Info" in wb.sheetnames:
        wb["Benchmark Info"].column_dimensions["B"].width = info.INFO_VALUE_WIDTH
    wb.save(out_file)
    return out_file


def _summary_writers(highlight: Highlight) -> list[_SheetWriter]:
    return [
        partial(summary.write, highlight=highlight),
        partial(rankings.write, highlight=highlight),
        partial(wilcoxon.write, highlight=highlight),
    ]


def _write_workbook(
    result: BenchmarkResult, out_file: Path, highlight: Highlight, charts: tuple[ChartKind, ...]
) -> Path:
    writers = [*_summary_writers(highlight), details.write, convergence.write, info.write]
    return _save(result, out_file, writers, charts)


def _profile_dim(result: BenchmarkResult) -> int | str:
    ndim = result.config.get("ndim")
    if isinstance(ndim, int) and not isinstance(ndim, bool):
        return ndim
    dims = {st.ndim for algo_dict in result.stats.values() for st in algo_dict.values()}
    if len(dims) == 1:
        return next(iter(dims))
    return ",".join(str(d) for d in sorted(dims)) if dims else ""


def _profile_prefix(label: str, result: BenchmarkResult) -> list[object]:
    return [
        label,
        _profile_dim(result),
        sanitize(result.config.get("epoch")),
        sanitize(result.config.get("pop_size")),
    ]


def _format_stop(stop: object) -> str:
    if isinstance(stop, Mapping):
        if not stop:
            return "none (exact NFE)"
        return ", ".join(f"{key}={stop[key]}" for key in sorted(stop, key=str))
    return str(stop)


def _write_multi_info(
    wb: Workbook, pairs: list[tuple[str, BenchmarkResult]], ref_algo: str
) -> set[int]:
    info.write(wb, pairs[0][1], ref_algo)
    ws = wb["Benchmark Info"]
    ws.append([])
    ws.append(["Profiles"])
    title_row = ws.max_row
    ws.cell(row=title_row, column=1).font = BOLD
    headers = [*_PREFIX_HEADERS, "Suite", "Kind", "n_trials", "n_problems", "Stop"]
    ws.append(headers)
    style_header(ws, ws.max_row, len(headers))
    aligns = [*_PREFIX_ALIGNS, LEFT, CENTER, CENTER, CENTER, LEFT]
    fmts: list[str | None] = [*_PREFIX_FMTS, None, None, "#,##0", "#,##0", None]
    for label, res in pairs:
        cfg = res.config
        ws.append(
            [
                *_profile_prefix(label, res),
                cfg.get("suite", "Custom"),
                str(cfg.get("kind", "continuous")),
                sanitize(cfg.get("n_trials")),
                sanitize(cfg.get("n_problems")),
                _format_stop(cfg.get("stop", {})),
            ]
        )
        style_body(ws, ws.max_row, aligns, fmts)
    return {title_row}


def _collect_algorithms(pairs: list[tuple[str, BenchmarkResult]]) -> list[str]:
    algorithms: list[str] = []
    seen: set[str] = set()
    for _, res in pairs:
        for algo in cast("list[str]", res.config.get("algorithms", [])):
            if algo not in seen:
                seen.add(algo)
                algorithms.append(algo)
    return algorithms


def _multi_rank_formula(
    mean_letters: dict[str, str], mean_first: str, mean_last: str, algo: str, row: int
) -> str:
    cell = f"{mean_letters[algo]}{row}"
    block = f"${mean_first}{row}:${mean_last}{row}"
    better = (
        f'IF($E{row}="max",'
        f"SUMPRODUCT(ISNUMBER({block})*({block}>{cell}+1E-12)),"
        f"SUMPRODUCT(ISNUMBER({block})*({block}<{cell}-1E-12)))"
    )
    ties = f"SUMPRODUCT(ISNUMBER({block})*({block}>={cell}-1E-12)*({block}<={cell}+1E-12))"
    return f"=IF(ISNUMBER({cell}),1+{better}+({ties}-1)/2,{len(mean_letters)})"


def _write_multi_summary(
    wb: Workbook, pairs: list[tuple[str, BenchmarkResult]], ref_algo: str, *, highlight: Highlight
) -> set[int]:
    algorithms = _collect_algorithms(pairs)
    rivals = [a for a in algorithms if a != ref_algo]
    fixed_headers = ["Profile", *summary.FIXED_HEADERS]
    headers = [
        *fixed_headers,
        *(f"{a} Mean" for a in algorithms),
        *(f"{a} Std" for a in algorithms),
        *(f"{a} Rank" for a in algorithms),
        *(f"{a} Sig" for a in rivals),
        *(f"{a} Sig Holm" for a in rivals),
    ]
    n, r_cnt = len(algorithms), len(rivals)
    first = len(fixed_headers) + 1
    mean_letters = {a: get_column_letter(first + i) for i, a in enumerate(algorithms)}
    rank_letters = {a: get_column_letter(first + 2 * n + i) for i, a in enumerate(algorithms)}
    sig_letters = {a: get_column_letter(first + 3 * n + i) for i, a in enumerate(rivals)}
    sig_holm_letters = {a: get_column_letter(first + 3 * n + r_cnt + i) for i, a in enumerate(rivals)}
    mean_first = get_column_letter(first)
    mean_last = get_column_letter(first + max(n, 1) - 1)

    ws = cast("Worksheet", wb.create_sheet(title="Summary Comparison"))
    ws.freeze_panes = "F5"
    ws.append(["cmenlab Benchmark - Algorithm Performance Comparison"])
    ws.cell(row=1, column=1).font = TITLE
    trials_set = {res.config.get("n_trials", "N/A") for _, res in pairs}
    n_trials = next(iter(trials_set)) if len(trials_set) == 1 else "varies"
    generated = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    ws.append(
        [
            (
                f"Generated on {generated} | Mean and sample standard deviation of final fitness over "
                f"{n_trials} independent runs | Sense: min = lower is better, max = higher is better"
            )
        ]
    )
    ws.cell(row=2, column=1).font = NOTE
    ws.append([])
    ws.append(headers)
    style_header(ws, summary.HEADER_ROW, len(headers))

    aligns = [LEFT, LEFT, *[CENTER] * (len(headers) - 2)]
    fmts: list[str | None] = [
        None,
        None,
        None,
        "#,##0",
        None,
        *([summary.SCI] * 2 * n),
        *([None] * n),
        *([None] * 2 * r_cnt),
    ]
    row = summary.FIRST_DATA_ROW
    for label, res in pairs:
        for prob_name, algo_dict in res.stats.items():
            if not algo_dict:
                continue
            first_st = next(iter(algo_dict.values()))
            comps = res.wilcoxon_results.get(prob_name, {})
            stats = [algo_dict.get(a) for a in algorithms]
            ws.append(
                [
                    label,
                    prob_name,
                    first_st.problem_category,
                    sanitize(first_st.ndim),
                    "max" if first_st.maximize else "min",
                    *(sanitize(st.mean) if st else None for st in stats),
                    *(sanitize(st.std) if st else None for st in stats),
                    *(_multi_rank_formula(mean_letters, mean_first, mean_last, a, row) for a in algorithms),
                    *(summary.SIGN_VALUE[comps[a].sign] if a in comps else 0 for a in rivals),
                    *(summary.SIGN_VALUE[comps[a].sign_holm] if a in comps else 0 for a in rivals),
                ]
            )
            style_body(ws, row, aligns, fmts)
            for letter in rank_letters.values():
                ws[f"{letter}{row}"].number_format = "0.0"
            for letter in [*sig_letters.values(), *sig_holm_letters.values()]:
                ws[f"{letter}{row}"].number_format = summary.SIGN_FORMAT
            row += 1

    if row == summary.FIRST_DATA_ROW:
        return {1, 2}
    last_row = row - 1
    add_table(ws, "tblSummary", summary.HEADER_ROW, last_row, len(headers))
    top = f"{mean_first}{summary.FIRST_DATA_ROW}"
    block = f"${mean_first}{summary.FIRST_DATA_ROW}:${mean_last}{summary.FIRST_DATA_ROW}"
    hl_formula = (
        f'AND(ISNUMBER({top}),IF($E{summary.FIRST_DATA_ROW}="max",'
        f"{top}>=MAX({block})-1E-12,{top}<=MIN({block})+1E-12))"
    )
    font, fill = best_style(highlight)
    ws.conditional_formatting.add(
        f"{top}:{mean_last}{last_row}", FormulaRule(formula=[hl_formula], font=font, fill=fill)
    )
    footnote_row = _write_multi_summary_footer(
        ws, algorithms, ref_algo, rank_letters, sig_letters, sig_holm_letters, last_row
    )
    return {1, 2, *range(last_row + 2, footnote_row + 1)}


def _write_multi_summary_footer(  # noqa: PLR0913, PLR0917  # summary footer layout needs column maps
    ws: Worksheet,
    algorithms: list[str],
    ref_algo: str,
    rank_letters: dict[str, str],
    sig_letters: dict[str, str],
    sig_holm_letters: dict[str, str],
    last_row: int,
) -> int:
    def wtl(letters: dict[str, str]) -> list[str]:
        out: list[str] = []
        for a in algorithms:
            if a in letters:
                rng = f"{letters[a]}{summary.FIRST_DATA_ROW}:{letters[a]}{last_row}"
                wins, losses = f"COUNTIF({rng},1)", f"COUNTIF({rng},-1)"
                out.append(f'={wins}&" / "&(ROWS({rng})-{wins}-{losses})&" / "&{losses}')
            else:
                out.append("Reference")
        return out

    def over_ranks(function: str, suffix: str = "") -> list[str]:
        return [
            f"={function}({rank_letters[a]}{summary.FIRST_DATA_ROW}:{rank_letters[a]}{last_row}{suffix})"
            for a in algorithms
        ]

    rows = [
        (f"{ref_algo} vs competitor W/T/L (Raw)", wtl(sig_letters), None),
        (f"{ref_algo} vs competitor W/T/L (Holm)", wtl(sig_holm_letters), None),
        ("Problems where uniquely best", over_ranks("COUNTIF", ",1"), "#,##0"),
        ("Friedman mean rank", over_ranks("AVERAGE"), "0.000"),
    ]
    row = last_row + 1
    for label, values, fmt in rows:
        row += 1
        for ci, value in enumerate([label, None, None, None, None, *values], start=1):
            cell = ws.cell(row=row, column=ci, value=value)
            cell.font, cell.fill, cell.border = BOLD, FILL_SUB, BORDER
            cell.alignment = LEFT if ci == 1 else CENTER
            if fmt is not None and fmt != "" and ci > 5:
                cell.number_format = fmt
    footnote_row = row + 2
    ncols = 5 + 3 * len(algorithms) + 2 * max(len(algorithms) - 1, 0)
    note_cell = ws.cell(
        row=footnote_row,
        column=1,
        value=(
            f"Note: Wilcoxon rank-sum test (two-sided, Mann-Whitney U) of {ref_algo} against each "
            f"competitor, alpha=0.05. (+) {ref_algo} significantly better, (-) {ref_algo} significantly "
            "worse, (=) no significant difference. Holm columns are adjusted over all problem-competitor "
            "tests of the same profile. The highlighted Mean is the best of its row."
        ),
    )
    note_cell.font, note_cell.alignment = FOOTNOTE, WRAP
    ws.merge_cells(start_row=footnote_row, start_column=1, end_row=footnote_row, end_column=max(ncols, 8))
    ws.row_dimensions[footnote_row].height = 45
    return footnote_row


def _positions(ranks: dict[str, float]) -> list[tuple[int, str, float]]:
    ordered = sorted(ranks.items(), key=lambda item: item[1])
    return [
        (1 + sum(other < value - 1e-12 for other in ranks.values()), algo, value) for algo, value in ordered
    ]


def _style_ranked_row(
    ws: Worksheet,
    aligns: list[Alignment],
    fmts: list[str | None],
    flags: tuple[bool, bool],
    highlight: Highlight,
) -> None:
    is_ref, is_best = flags
    font, fill = best_style(highlight) if is_best else (None, None)
    style_body(
        ws,
        ws.max_row,
        aligns,
        fmts,
        font=font or (BOLD if is_ref else REGULAR),
        fill=fill or (FILL_SUB if is_ref else None),
    )


def _omnibus_items(ft: FriedmanTestResult) -> list[tuple[str, object, str]]:
    if ft.k_algorithms == 2:
        tests: list[tuple[str, object, str]] = [
            ("W_Statistic", ft.chi2_f, "0.000"),
            ("p_Value", ft.p_value_chi2, "0.000E+00"),
        ]
    else:
        tests = [
            ("Chi2_F", ft.chi2_f, "0.000"),
            ("p_Value_Chi2", ft.p_value_chi2, "0.000E+00"),
            ("Iman_Davenport_FF", ft.iman_davenport_ff, "0.000"),
            ("p_Value_FF", ft.p_value_ff, "0.000E+00"),
        ]
    return [*tests, ("N_Problems", ft.n_problems, "#,##0"), ("K_Algorithms", ft.k_algorithms, "#,##0")]


def _write_multi_cat_ranks(
    ws: Worksheet, pairs: list[tuple[str, BenchmarkResult]], ref_algo: str, highlight: Highlight
) -> None:
    cat_entries = [
        (label, res, cats)
        for label, res in pairs
        if (cats := compute_friedman_ranks_by_category(res.stats))
    ]
    if not cat_entries:
        return
    ws.append([])
    ws.append(["Per-Category Friedman Rankings"])
    ws.cell(row=ws.max_row, column=1).font = BOLD
    headers = [*_PREFIX_HEADERS, "Category", "Rank", "Algorithm", "Friedman Mean Rank"]
    ws.append(headers)
    style_header(ws, ws.max_row, len(headers))
    aligns = [*_PREFIX_ALIGNS, LEFT, CENTER, CENTER, CENTER]
    fmts: list[str | None] = [*_PREFIX_FMTS, None, "#,##0", None, "0.000"]
    for label, res, cats in cat_entries:
        prefix = _profile_prefix(label, res)
        for cat, ranks_dict in sorted(cats.items()):
            for rank_pos, algo, avg_r in _positions(ranks_dict):
                ws.append([*prefix, cat, rank_pos, algo, sanitize(avg_r)])
                _style_ranked_row(ws, aligns, fmts, (algo == ref_algo, rank_pos == 1), highlight)


def _write_multi_dim_ranks(
    ws: Worksheet, pairs: list[tuple[str, BenchmarkResult]], ref_algo: str, highlight: Highlight
) -> None:
    dim_entries = [
        (label, res, dims)
        for label, res in pairs
        if (dims := compute_friedman_ranks_by_ndim(res.stats))
    ]
    if not dim_entries:
        return
    ws.append([])
    ws.append(["Per-Dimension Friedman Rankings"])
    ws.cell(row=ws.max_row, column=1).font = BOLD
    two = len(pairs[0][1].friedman_ranks) == 2
    stat_headers = ["W_Statistic", "p_Value"] if two else ["Chi2_F", "p_Value_Chi2"]
    headers = [*_PREFIX_HEADERS, "Dimension", "Rank", "Algorithm", "Friedman Mean Rank", *stat_headers]
    ws.append(headers)
    style_header(ws, ws.max_row, len(headers))
    aligns = [*_PREFIX_ALIGNS, *[CENTER] * 6]
    fmts: list[str | None] = [*_PREFIX_FMTS, "#,##0", "#,##0", None, "0.000", "0.000", "0.000E+00"]
    for label, res, dims in dim_entries:
        prefix = _profile_prefix(label, res)
        dim_tests = compute_friedman_test_by_ndim(res.stats)
        for dim, ranks_dict in sorted(dims.items()):
            ft_dim = dim_tests.get(dim)
            chi2_val = sanitize(ft_dim.chi2_f) if ft_dim is not None else None
            p_val = sanitize(ft_dim.p_value_chi2) if ft_dim is not None else None
            for rank_pos, algo, avg_r in _positions(ranks_dict):
                ws.append([*prefix, dim, rank_pos, algo, sanitize(avg_r), chi2_val, p_val])
                _style_ranked_row(ws, aligns, fmts, (algo == ref_algo, rank_pos == 1), highlight)


def _write_multi_posthoc(
    ws: Worksheet, pairs: list[tuple[str, BenchmarkResult]], ref_algo: str, highlight: Highlight
) -> None:
    ph_entries = [
        (label, res, rows)
        for label, res in pairs
        if (rows := compute_friedman_posthoc(res.stats, ref_algo, res.friedman_ranks))
    ]
    if not ph_entries:
        return
    ws.append([])
    ws.append([f"Friedman Post-Hoc z-test, Holm-adjusted, alpha=0.05 (reference: {ref_algo})"])
    ws.cell(row=ws.max_row, column=1).font = BOLD
    headers = [
        *_PREFIX_HEADERS,
        "Algorithm",
        "Rank_Algo",
        f"Rank_{ref_algo}",
        "Z_Score",
        "p_Value",
        "p_Value_Holm",
        "Significant",
    ]
    ws.append(headers)
    style_header(ws, ws.max_row, len(headers))
    aligns = [*_PREFIX_ALIGNS, LEFT, RIGHT, RIGHT, RIGHT, RIGHT, RIGHT, CENTER]
    fmts: list[str | None] = [*_PREFIX_FMTS, None, "0.000", "0.000", "0.000", "0.000E+00", "0.000E+00", None]
    for label, res, rows in ph_entries:
        prefix = _profile_prefix(label, res)
        for prow in rows:
            ws.append(
                [
                    *prefix,
                    prow["algorithm"],
                    sanitize(prow["rank_algo"]),
                    sanitize(prow["rank_ref"]),
                    sanitize(prow["z"]),
                    sanitize(prow["p_value"]),
                    sanitize(prow["p_value_holm"]),
                    "Yes" if prow["significant"] else "No",
                ]
            )
            rr = ws.max_row
            style_body(ws, rr, aligns, fmts)
            if prow["significant"] and cast("float", prow["rank_algo"]) > cast("float", prow["rank_ref"]):
                sig_cell = ws.cell(row=rr, column=len(headers))
                font, fill = best_style(highlight)
                if font:
                    sig_cell.font = font
                if fill:
                    sig_cell.fill = fill


def _write_multi_rankings(
    wb: Workbook, pairs: list[tuple[str, BenchmarkResult]], ref_algo: str, *, highlight: Highlight
) -> set[int]:
    ws = cast("Worksheet", wb.create_sheet(title="Statistical Rankings"))
    ws.freeze_panes = "E5"
    ws.append(["Friedman Mean Ranks on Mean Fitness Across All Problems"])
    ws.cell(row=1, column=1).font = TITLE
    ws.append(["Lower mean rank is better (1 = best on every problem)"])
    ws.cell(row=2, column=1).font = NOTE
    ws.append([])

    headers = [*_PREFIX_HEADERS, "Rank", "Algorithm", "Friedman Mean Rank"]
    ws.append(headers)
    style_header(ws, 4, len(headers))
    aligns = [*_PREFIX_ALIGNS, CENTER, CENTER, CENTER]
    fmts: list[str | None] = [*_PREFIX_FMTS, "#,##0", None, "0.000"]
    for label, res in pairs:
        prefix = _profile_prefix(label, res)
        for rank_pos, algo, avg_r in _positions(res.friedman_ranks):
            ws.append([*prefix, rank_pos, algo, sanitize(avg_r)])
            _style_ranked_row(ws, aligns, fmts, (algo == ref_algo, rank_pos == 1), highlight)

    omni_entries = [(label, res, res.friedman_test) for label, res in pairs if res.friedman_test is not None]
    if omni_entries:
        ws.append([])
        omni_headers = [*_PREFIX_HEADERS, "Omnibus_Metric", "Value"]
        ws.append(omni_headers)
        style_header(ws, ws.max_row, len(omni_headers))
        for label, res, ft in omni_entries:
            prefix = _profile_prefix(label, res)
            for metric_name, val, num_fmt in _omnibus_items(ft):
                sval = sanitize(val)
                ws.append([*prefix, metric_name, sval])
                style_body(ws, ws.max_row, [*_PREFIX_ALIGNS, LEFT, RIGHT], [*_PREFIX_FMTS, None, num_fmt])

    _write_multi_cat_ranks(ws, pairs, ref_algo, highlight)
    _write_multi_dim_ranks(ws, pairs, ref_algo, highlight)
    _write_multi_posthoc(ws, pairs, ref_algo, highlight)
    return {1, 2}


def _wilcoxon_row(prob_name: str, algo_name: str, comp: object) -> list[object]:
    if not isinstance(comp, WilcoxonComparison):
        return [prob_name, algo_name, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, "=", 1.0, "="]
    return [
        comp.problem_name,
        comp.baseline_algorithm,
        sanitize(comp.target_mean),
        sanitize(comp.baseline_mean),
        sanitize(comp.mean_diff),
        sanitize(comp.improvement_pct),
        sanitize(comp.statistic),
        sanitize(comp.z_score),
        sanitize(comp.p_value),
        sanitize(comp.effect_size_r),
        comp.sign,
        sanitize(comp.p_value_holm),
        comp.sign_holm,
    ]


def _write_multi_wilcoxon(
    wb: Workbook, pairs: list[tuple[str, BenchmarkResult]], ref_algo: str, *, highlight: Highlight
) -> set[int]:
    ws = cast("Worksheet", wb.create_sheet(title="Wilcoxon Analysis"))
    ws.freeze_panes = "G2"
    headers = [
        *_PREFIX_HEADERS,
        "Problem",
        "Baseline_Algorithm",
        f"{ref_algo}_Mean",
        "Baseline_Mean",
        "Mean_Diff",
        "Improvement_%",
        "U_Statistic",
        "Z_Score",
        "p_Value",
        "Effect_Size_r",
        "Outcome",
        "p_Value_Holm",
        "Outcome_Holm",
    ]
    ws.append(headers)
    style_header(ws, 1, len(headers))
    aligns = [*_PREFIX_ALIGNS, *wilcoxon.ALIGNS]
    fmts: list[str | None] = [*_PREFIX_FMTS, *wilcoxon.FMTS]
    offset = len(_PREFIX_HEADERS)
    for label, res in pairs:
        prefix = _profile_prefix(label, res)
        r_ref = ref_algorithm(res)
        for prob_name, algo_dict in res.wilcoxon_results.items():
            for algo_name, comp in algo_dict.items():
                if algo_name == r_ref:
                    continue
                data = [*prefix, *_wilcoxon_row(prob_name, algo_name, comp)]
                ws.append(data)
                rr = ws.max_row
                style_body(ws, rr, aligns, fmts)
                for ci in (offset + 11, offset + 13):
                    if data[ci - 1] == "+":
                        cell = ws.cell(row=rr, column=ci)
                        font, fill = best_style(highlight)
                        if font:
                            cell.font = font
                        if fill:
                            cell.fill = fill
    add_table(ws, "tblWilcoxon", 1, ws.max_row, len(headers))
    return set()


def _detail_row(
    st: ProblemAlgorithmStats, f_rank: float, comp: object, extras: list[str], *, stops: bool
) -> list[object]:
    if isinstance(comp, WilcoxonComparison):
        p_val, sign, p_val_holm, sign_holm = comp.p_value, comp.sign, comp.p_value_holm, comp.sign_holm
    else:
        p_val, sign, p_val_holm, sign_holm = 1.0, "=", 1.0, "="
    return [
        st.problem_name,
        st.problem_category,
        sanitize(st.ndim),
        st.algorithm_name,
        sanitize(st.n_trials),
        sanitize(st.f_global),
        *(sanitize(getattr(st, attr)) for _, attr in DETAIL_COLUMNS),
        *([stop_reasons_text(st.stop_reasons)] if stops else []),
        sanitize(f_rank),
        sanitize(p_val),
        sign,
        sanitize(p_val_holm),
        sign_holm,
        *(sanitize(st.values.get(key)) for key in extras),
    ]


def _write_multi_details(
    wb: Workbook, pairs: list[tuple[str, BenchmarkResult]], _ref_algo: str
) -> set[int]:
    extras = sorted({key for _, res in pairs for key in extra_value_keys(res)})
    stops = any(has_stop_reasons(res) for _, res in pairs)
    at = details.HEADERS.index("Friedman_Rank")
    headers = [
        *_PREFIX_HEADERS,
        *details.HEADERS[:at],
        *([details.STOP_HEADER] if stops else []),
        *details.HEADERS[at:],
        *extras,
    ]
    ws = cast("Worksheet", wb.create_sheet(title="Detailed Metrics"))
    ws.freeze_panes = "E2"
    ws.append(headers)
    style_header(ws, 1, len(headers))

    aligns = [
        *_PREFIX_ALIGNS,
        *details.ALIGNS[:at],
        *([LEFT] if stops else []),
        *details.ALIGNS[at:],
        *([RIGHT] * len(extras)),
    ]
    fmts: list[str | None] = [
        *_PREFIX_FMTS,
        *details.FMTS[:at],
        *([None] if stops else []),
        *details.FMTS[at:],
        *([None] * len(extras)),
    ]
    for label, res in pairs:
        prefix = _profile_prefix(label, res)
        for prob_name, algo_dict in res.stats.items():
            for algo_name, st in algo_dict.items():
                comp = res.wilcoxon_results.get(prob_name, {}).get(algo_name)
                f_rank = res.friedman_ranks.get(algo_name, float("nan"))
                ws.append([*prefix, *_detail_row(st, f_rank, comp, extras, stops=stops)])
                style_body(ws, ws.max_row, aligns, fmts)

    add_table(ws, "tblDetails", 1, ws.max_row, len(headers))
    return set()


def _write_multi_convergence(
    wb: Workbook, pairs: list[tuple[str, BenchmarkResult]], _ref_algo: str
) -> set[int]:
    ws = cast("Worksheet", wb.create_sheet(title="Convergence Trajectories"))
    ws.freeze_panes = "A2"
    headers = [*_PREFIX_HEADERS, *convergence.HEADERS]
    aligns = [*_PREFIX_ALIGNS, *convergence.ALIGNS]
    fmts: list[str | None] = [*_PREFIX_FMTS, *convergence.FMTS]
    ws.append(headers)
    style_header(ws, 1, len(headers))

    for label, res in pairs:
        prefix = _profile_prefix(label, res)
        for prob_name, algo_dict in res.stats.items():
            for algo_name, st in algo_dict.items():
                conv_len = len(st.mean_convergence)
                if not conv_len:
                    continue
                for idx in np.linspace(0, conv_len - 1, min(convergence.SAMPLES, conv_len), dtype=int):
                    nfe_v = (
                        st.mean_nfe_trajectory[idx] if idx < len(st.mean_nfe_trajectory) else float("nan")
                    )
                    div_v = (
                        st.diversity_trajectory[idx] if idx < len(st.diversity_trajectory) else float("nan")
                    )
                    exp_v = (
                        st.exploration_trajectory[idx]
                        if idx < len(st.exploration_trajectory)
                        else float("nan")
                    )
                    ept_v = (
                        st.exploitation_trajectory[idx]
                        if idx < len(st.exploitation_trajectory)
                        else float("nan")
                    )
                    ws.append(
                        [
                            *prefix,
                            prob_name,
                            algo_name,
                            int(idx) + 1,
                            sanitize(nfe_v),
                            sanitize(st.mean_convergence[idx]),
                            sanitize(div_v),
                            sanitize(exp_v),
                            sanitize(ept_v),
                        ]
                    )
                    style_body(ws, ws.max_row, aligns, fmts)

    add_table(ws, "tblConvergence", 1, ws.max_row, len(headers))
    return set()


def _write_multi_workbook(
    pairs: list[tuple[str, BenchmarkResult]], out_file: Path, highlight: Highlight
) -> Path:
    writers: list[_MultiSheetWriter] = [
        partial(_write_multi_summary, highlight=highlight),
        partial(_write_multi_rankings, highlight=highlight),
        partial(_write_multi_wilcoxon, highlight=highlight),
        _write_multi_details,
        _write_multi_convergence,
        _write_multi_info,
    ]
    return _save_multi(pairs, out_file, writers)


def _file_name(problem: str) -> str:
    return re.sub(r"[^\w.-]+", "_", problem).strip("_") or "problem"


def _write_problem_conv_rows(
    write_row: Callable[[Sequence[object]], object],
    algo_dict: dict[str, ProblemAlgorithmStats],
    prefix: Sequence[object] = (),
) -> None:
    for algo, st in algo_dict.items():
        columns: list[Sequence[float]] = [
            st.mean_nfe_trajectory,
            st.mean_convergence,
            st.diversity_trajectory,
            st.exploration_trajectory,
            st.exploitation_trajectory,
        ]
        for i in range(len(st.mean_convergence)):
            values = [c[i] if i < len(c) else math.nan for c in columns]
            write_row(
                [
                    *prefix,
                    algo,
                    i + 1,
                    *("" if isinstance(v, float) and not math.isfinite(v) else v for v in values),
                ]
            )


def _write_convergence_csvs(result: BenchmarkResult, out_dir: Path) -> Path:
    """One CSV per problem with every epoch of every algorithm (the workbook samples 25 points)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for problem, algo_dict in result.stats.items():
        with (out_dir / f"{_file_name(problem)}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "Algorithm",
                    "Epoch",
                    "NFE",
                    "Mean_Best_Fitness",
                    "Mean_Diversity",
                    "Exploration_pct",
                    "Exploitation_pct",
                ]
            )
            _write_problem_conv_rows(writer.writerow, algo_dict)
    return out_dir


def _write_convergence_csvs_multi(pairs: list[tuple[str, BenchmarkResult]], out_dir: Path) -> Path:
    """One CSV per problem combining every profile with leading Profile,Dim,Epoch,Pop_Size columns."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_problem: dict[str, list[tuple[str, BenchmarkResult, dict[str, ProblemAlgorithmStats]]]] = {}
    for label, res in pairs:
        for problem, algo_dict in res.stats.items():
            by_problem.setdefault(problem, []).append((label, res, algo_dict))
    for problem, entries in by_problem.items():
        with (out_dir / f"{_file_name(problem)}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    *_PREFIX_HEADERS,
                    "Algorithm",
                    "Epoch",
                    "NFE",
                    "Mean_Best_Fitness",
                    "Mean_Diversity",
                    "Exploration_pct",
                    "Exploitation_pct",
                ]
            )
            for label, res, algo_dict in entries:
                _write_problem_conv_rows(writer.writerow, algo_dict, _profile_prefix(label, res))
    return out_dir


def _write_report(result: BenchmarkResult, out_dir: Path, highlight: Highlight) -> dict[str, Path]:
    return {
        "summary": _save(
            result, out_dir / "summary.xlsx", [*_summary_writers(highlight), info.write], ("ranking",)
        ),
        "details": _save(result, out_dir / "details.xlsx", [details.write], ()),
        "convergence": _write_convergence_csvs(result, out_dir / "convergence"),
    }


def _write_multi_report(
    pairs: list[tuple[str, BenchmarkResult]], out_dir: Path, highlight: Highlight
) -> dict[str, Path]:
    return {
        "summary": _save_multi(
            pairs,
            out_dir / "summary.xlsx",
            [
                partial(_write_multi_summary, highlight=highlight),
                partial(_write_multi_rankings, highlight=highlight),
                partial(_write_multi_wilcoxon, highlight=highlight),
                _write_multi_info,
            ],
        ),
        "details": _save_multi(pairs, out_dir / "details.xlsx", [_write_multi_details]),
        "convergence": _write_convergence_csvs_multi(pairs, out_dir / "convergence"),
    }


def _normalize_results(
    result: BenchmarkResult | Sequence[BenchmarkResult],
) -> tuple[BenchmarkResult | None, list[tuple[str, BenchmarkResult]]]:
    if not isinstance(result, Sequence):
        return result, []
    results = as_result_list(result)
    if not results:
        raise ValueError("result sequence must not be empty")
    if len(results) == 1:
        return results[0], []
    return None, labelled(results)


def export_benchmark_report(
    result: BenchmarkResult | Sequence[BenchmarkResult],
    output_dir: str | Path = "benchmark_report",
    *,
    highlight: Highlight = "both",
) -> dict[str, Path]:
    """Write the results split into small files instead of one large workbook.

    ``output_dir`` receives ``summary.xlsx`` (summary, rankings, Wilcoxon, run info),
    ``details.xlsx`` (detailed metrics) and ``convergence/<problem>.csv`` (every epoch, one file per problem).
    Returns ``{"summary": path, "details": path, "convergence": directory}``.

    Both a single ``BenchmarkResult`` and a sequence of results write one consolidated report.
    """
    if highlight not in get_args(Highlight):
        raise ValueError(f"highlight must be one of {get_args(Highlight)}, got {highlight!r}")
    out_dir = Path(output_dir).resolve()
    single, pairs = _normalize_results(result)
    if single is not None:
        return _write_report(single, out_dir, highlight)
    return _write_multi_report(pairs, out_dir, highlight)


def export_benchmark_to_excel(
    result: BenchmarkResult | Sequence[BenchmarkResult],
    output_path: str | Path = "benchmark_results.xlsx",
    *,
    highlight: Highlight = "both",
    charts: Sequence[ChartKind] = CHART_KINDS,
) -> Path:
    """Write a styled ``.xlsx`` workbook (summary, rankings, Wilcoxon, metrics, convergence, info, charts).

    Both a single ``BenchmarkResult`` and a sequence of results write a single ``.xlsx`` workbook at
    ``output_path`` and return its resolved path. For a single result (or 1-element sequence), the
    standard 7-sheet layout (with ``Charts``) is written; for multiple profiles, all profiles are
    consolidated into one workbook with ``Profile`` / ``Dim`` / ``Epoch`` / ``Pop_Size`` columns.

    ``highlight`` marks best values with bold text (``"bold"``), a green background (``"fill"``) or
    ``"both"``. Rank and summary cells are Excel formulas: they have no value until a spreadsheet
    application opens the file.

    ``charts`` picks the native charts of the "Charts" sheet for single-profile exports; ``()`` leaves
    the sheet out. Only the ``.xlsx`` format is supported.
    """
    if highlight not in get_args(Highlight):
        raise ValueError(f"highlight must be one of {get_args(Highlight)}, got {highlight!r}")
    valid_charts = get_args(ChartKind)
    if unknown := [kind for kind in charts if kind not in valid_charts]:
        raise ValueError(f"charts must be taken from {valid_charts}, got {unknown}")
    base = Path(output_path).resolve()
    if base.suffix.lower() != ".xlsx":
        raise ValueError(f"only the .xlsx format is supported, got {base.name!r}")
    kinds = tuple(charts)
    single, pairs = _normalize_results(result)
    if single is not None:
        return _write_workbook(single, base, highlight, kinds)
    return _write_multi_workbook(pairs, base, highlight)
