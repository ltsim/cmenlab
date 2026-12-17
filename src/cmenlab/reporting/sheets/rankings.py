"""Sheet 2: Statistical Rankings - Friedman ranks, omnibus test, per-category/dimension ranks, post-hoc."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from cmenlab.benchmarking.metrics import (
    compute_friedman_posthoc,
    compute_friedman_ranks_by_category,
    compute_friedman_ranks_by_ndim,
    compute_friedman_test_by_ndim,
)
from cmenlab.reporting.sheets.styles import (
    BOLD,
    BORDER,
    CENTER,
    FILL_SUB,
    LEFT,
    NOTE,
    REGULAR,
    RIGHT,
    TITLE,
    Highlight,
    best_style,
    sanitize,
    style_body,
    style_header,
)

if TYPE_CHECKING:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment
    from openpyxl.worksheet.worksheet import Worksheet

    from cmenlab.benchmarking.metrics import FriedmanTestResult
    from cmenlab.benchmarking.runner import BenchmarkResult


def _write_title(ws: Worksheet) -> None:
    ws.append(["Friedman Mean Ranks on Mean Fitness Across All Problems"])
    ws.cell(row=1, column=1).font = TITLE
    ws.append(["Lower mean rank is better (1 = best on every problem)"])
    ws.cell(row=2, column=1).font = NOTE
    ws.append([])


def _positions(ranks: dict[str, float]) -> list[tuple[int, str, float]]:
    """(position, algorithm, mean rank) best first; tied mean ranks share a position."""
    ordered = sorted(ranks.items(), key=lambda item: item[1])
    return [
        (1 + sum(other < value - 1e-12 for other in ranks.values()), algo, value) for algo, value in ordered
    ]


def _style_ranked_row(  # noqa: PLR0913  # row geometry plus the two flags that pick its look
    ws: Worksheet,
    row: int,
    aligns: list[Alignment],
    fmts: list[str | None],
    *,
    is_ref: bool,
    is_best: bool,
    highlight: Highlight,
) -> None:
    font, fill = best_style(highlight) if is_best else (None, None)
    style_body(
        ws,
        row,
        aligns,
        fmts,
        font=font or (BOLD if is_ref else REGULAR),
        fill=fill or (FILL_SUB if is_ref else None),
    )


def _write_average_ranks(ws: Worksheet, result: BenchmarkResult, ref_algo: str, highlight: Highlight) -> None:
    ws.append(["Rank", "Algorithm", "Friedman Mean Rank"])
    style_header(ws, 4, 3)
    for rank_pos, algo, avg_r in _positions(result.friedman_ranks):
        ws.append([rank_pos, algo, sanitize(avg_r)])
        _style_ranked_row(
            ws,
            ws.max_row,
            [CENTER] * 3,
            ["#,##0", None, "0.000"],
            is_ref=algo == ref_algo,
            is_best=rank_pos == 1,
            highlight=highlight,
        )


def _write_omnibus(ws: Worksheet, ft: FriedmanTestResult) -> None:
    ws.append([])
    two = ft.k_algorithms == 2  # compute_friedman_test runs a Wilcoxon on problem means then
    ws.append(["Wilcoxon Test on Problem Means" if two else "Friedman Omnibus Test", "Value"])
    style_header(ws, ws.max_row, 2)
    tests = (
        [("W_Statistic", ft.chi2_f, "0.000"), ("p_Value", ft.p_value_chi2, "0.000E+00")]
        if two
        else [
            ("Chi2_F", ft.chi2_f, "0.000"),
            ("p_Value_Chi2", ft.p_value_chi2, "0.000E+00"),
            ("Iman_Davenport_FF", ft.iman_davenport_ff, "0.000"),
            ("p_Value_FF", ft.p_value_ff, "0.000E+00"),
        ]
    )
    for label, val, num_fmt in [
        *tests,
        ("N_Problems", ft.n_problems, "#,##0"),
        ("K_Algorithms", ft.k_algorithms, "#,##0"),
    ]:
        sval = sanitize(val)
        ws.append([label, sval])
        rr = ws.max_row
        ws.cell(row=rr, column=1).font = BOLD
        ws.cell(row=rr, column=1).border = BORDER
        c2 = ws.cell(row=rr, column=2)
        c2.font, c2.border, c2.alignment = REGULAR, BORDER, RIGHT
        if isinstance(sval, (int, float)):
            c2.number_format = num_fmt


def _write_category_ranks(
    ws: Worksheet, result: BenchmarkResult, ref_algo: str, highlight: Highlight
) -> None:
    cat_ranks = compute_friedman_ranks_by_category(result.stats)
    if not cat_ranks:
        return
    ws.append([])
    ws.append(["Per-Category Friedman Rankings"])
    ws.cell(row=ws.max_row, column=1).font = BOLD
    ws.append(["Category", "Rank", "Algorithm", "Friedman Mean Rank"])
    style_header(ws, ws.max_row, 4)
    for cat, ranks_dict in sorted(cat_ranks.items()):
        for rank_pos, algo, avg_r in _positions(ranks_dict):
            ws.append([cat, rank_pos, algo, sanitize(avg_r)])
            _style_ranked_row(
                ws,
                ws.max_row,
                [LEFT, CENTER, CENTER, CENTER],
                [None, "#,##0", None, "0.000"],
                is_ref=algo == ref_algo,
                is_best=rank_pos == 1,
                highlight=highlight,
            )


def _write_dimension_ranks(
    ws: Worksheet, result: BenchmarkResult, ref_algo: str, highlight: Highlight
) -> None:
    dim_ranks = compute_friedman_ranks_by_ndim(result.stats)
    if not dim_ranks:
        return
    dim_tests = compute_friedman_test_by_ndim(result.stats)
    ws.append([])
    ws.append(["Per-Dimension Friedman Rankings"])
    ws.cell(row=ws.max_row, column=1).font = BOLD
    two = len(result.friedman_ranks) == 2
    stat_headers = ["W_Statistic", "p_Value"] if two else ["Chi2_F", "p_Value_Chi2"]
    ws.append(["Dimension", "Rank", "Algorithm", "Friedman Mean Rank", *stat_headers])
    style_header(ws, ws.max_row, 6)
    for dim, ranks_dict in sorted(dim_ranks.items()):
        ft_dim = dim_tests.get(dim)
        chi2_val = sanitize(ft_dim.chi2_f) if ft_dim is not None else None
        p_val = sanitize(ft_dim.p_value_chi2) if ft_dim is not None else None
        for rank_pos, algo, avg_r in _positions(ranks_dict):
            ws.append([dim, rank_pos, algo, sanitize(avg_r), chi2_val, p_val])
            _style_ranked_row(
                ws,
                ws.max_row,
                [CENTER] * 6,
                ["#,##0", "#,##0", None, "0.000", "0.000", "0.000E+00"],
                is_ref=algo == ref_algo,
                is_best=rank_pos == 1,
                highlight=highlight,
            )


def _write_posthoc(ws: Worksheet, result: BenchmarkResult, ref_algo: str, highlight: Highlight) -> None:
    posthoc_rows = compute_friedman_posthoc(result.stats, ref_algo, result.friedman_ranks)
    if not posthoc_rows:
        return
    ws.append([])
    ws.append([f"Friedman Post-Hoc z-test, Holm-adjusted, alpha=0.05 (reference: {ref_algo})"])
    ws.cell(row=ws.max_row, column=1).font = BOLD
    ph_headers = [
        "Algorithm",
        "Rank_Algo",
        f"Rank_{ref_algo}",
        "Z_Score",
        "p_Value",
        "p_Value_Holm",
        "Significant",
    ]
    ws.append(ph_headers)
    style_header(ws, ws.max_row, len(ph_headers))
    for prow in posthoc_rows:
        ws.append(
            [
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
        style_body(
            ws,
            rr,
            [LEFT, RIGHT, RIGHT, RIGHT, RIGHT, RIGHT, CENTER],
            [None, "0.000", "0.000", "0.000", "0.000E+00", "0.000E+00", None],
        )
        # green only when the difference favours the reference
        if prow["significant"] and cast("float", prow["rank_algo"]) > cast("float", prow["rank_ref"]):
            sig_cell = ws.cell(row=rr, column=7)
            font, fill = best_style(highlight)
            if font:
                sig_cell.font = font
            if fill:
                sig_cell.fill = fill


def write(wb: Workbook, result: BenchmarkResult, ref_algo: str, *, highlight: Highlight) -> set[int]:
    """Write sheet 2; returns rows the column-autowidth pass must ignore."""
    ws = cast("Worksheet", wb.create_sheet(title="Statistical Rankings"))
    ws.freeze_panes = "A5"
    _write_title(ws)
    _write_average_ranks(ws, result, ref_algo, highlight)
    if result.friedman_test is not None:
        _write_omnibus(ws, result.friedman_test)
    _write_category_ranks(ws, result, ref_algo, highlight)
    _write_dimension_ranks(ws, result, ref_algo, highlight)
    _write_posthoc(ws, result, ref_algo, highlight)
    return {1, 2}
