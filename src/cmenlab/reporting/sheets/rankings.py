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
    PREFIX_ALIGNS,
    PREFIX_FMTS,
    PREFIX_HEADERS,
    REGULAR,
    RIGHT,
    TITLE,
    Highlight,
    best_style,
    profile_prefix,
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


def _omnibus_items(ft: FriedmanTestResult) -> list[tuple[str, object, str]]:
    tests: list[tuple[str, object, str]] = (
        [("W_Statistic", ft.chi2_f, "0.000"), ("p_Value", ft.p_value_chi2, "0.000E+00")]
        if ft.k_algorithms == 2  # compute_friedman_test runs a Wilcoxon on problem means then
        else [
            ("Chi2_F", ft.chi2_f, "0.000"),
            ("p_Value_Chi2", ft.p_value_chi2, "0.000E+00"),
            ("Iman_Davenport_FF", ft.iman_davenport_ff, "0.000"),
            ("p_Value_FF", ft.p_value_ff, "0.000E+00"),
        ]
    )
    return [*tests, ("N_Problems", ft.n_problems, "#,##0"), ("K_Algorithms", ft.k_algorithms, "#,##0")]


def _write_average_ranks(
    ws: Worksheet,
    pairs: list[tuple[str, BenchmarkResult]],
    ref_algo: str,
    highlight: Highlight,
    *,
    multi: bool,
) -> None:
    p_headers = PREFIX_HEADERS if multi else []
    p_aligns = PREFIX_ALIGNS if multi else []
    p_fmts: list[str | None] = PREFIX_FMTS if multi else []
    headers = [*p_headers, "Rank", "Algorithm", "Friedman Mean Rank"]
    ws.append(headers)
    style_header(ws, 4, len(headers))
    aligns = [*p_aligns, CENTER, CENTER, CENTER]
    fmts: list[str | None] = [*p_fmts, "#,##0", None, "0.000"]
    for label, res in pairs:
        prefix = profile_prefix(label, res) if multi else []
        for rank_pos, algo, avg_r in _positions(res.friedman_ranks):
            ws.append([*prefix, rank_pos, algo, sanitize(avg_r)])
            _style_ranked_row(
                ws,
                ws.max_row,
                aligns,
                fmts,
                is_ref=algo == ref_algo,
                is_best=rank_pos == 1,
                highlight=highlight,
            )


def _write_omnibus(ws: Worksheet, pairs: list[tuple[str, BenchmarkResult]], *, multi: bool) -> None:
    omni_entries = [(label, res, res.friedman_test) for label, res in pairs if res.friedman_test is not None]
    if not omni_entries:
        return
    ws.append([])
    if multi:
        headers = [*PREFIX_HEADERS, "Omnibus_Metric", "Value"]
        ws.append(headers)
        style_header(ws, ws.max_row, len(headers))
        aligns = [*PREFIX_ALIGNS, LEFT, RIGHT]
        for label, res, ft in omni_entries:
            prefix = profile_prefix(label, res)
            for metric_name, val, num_fmt in _omnibus_items(ft):
                ws.append([*prefix, metric_name, sanitize(val)])
                style_body(ws, ws.max_row, aligns, [*PREFIX_FMTS, None, num_fmt])
        return
    _, _, ft = omni_entries[0]
    two = ft.k_algorithms == 2
    ws.append(["Wilcoxon Test on Problem Means" if two else "Friedman Omnibus Test", "Value"])
    style_header(ws, ws.max_row, 2)
    for label, val, num_fmt in _omnibus_items(ft):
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
    ws: Worksheet,
    pairs: list[tuple[str, BenchmarkResult]],
    ref_algo: str,
    highlight: Highlight,
    *,
    multi: bool,
) -> None:
    cat_entries = [
        (label, res, cats) for label, res in pairs if (cats := compute_friedman_ranks_by_category(res.stats))
    ]
    if not cat_entries:
        return
    p_headers = PREFIX_HEADERS if multi else []
    p_aligns = PREFIX_ALIGNS if multi else []
    p_fmts: list[str | None] = PREFIX_FMTS if multi else []
    ws.append([])
    ws.append(["Per-Category Friedman Rankings"])
    ws.cell(row=ws.max_row, column=1).font = BOLD
    headers = [*p_headers, "Category", "Rank", "Algorithm", "Friedman Mean Rank"]
    ws.append(headers)
    style_header(ws, ws.max_row, len(headers))
    aligns = [*p_aligns, LEFT, CENTER, CENTER, CENTER]
    fmts: list[str | None] = [*p_fmts, None, "#,##0", None, "0.000"]
    for label, res, cats in cat_entries:
        prefix = profile_prefix(label, res) if multi else []
        for cat, ranks_dict in sorted(cats.items()):
            for rank_pos, algo, avg_r in _positions(ranks_dict):
                ws.append([*prefix, cat, rank_pos, algo, sanitize(avg_r)])
                _style_ranked_row(
                    ws,
                    ws.max_row,
                    aligns,
                    fmts,
                    is_ref=algo == ref_algo,
                    is_best=rank_pos == 1,
                    highlight=highlight,
                )


def _write_dimension_ranks(
    ws: Worksheet,
    pairs: list[tuple[str, BenchmarkResult]],
    ref_algo: str,
    highlight: Highlight,
    *,
    multi: bool,
) -> None:
    dim_entries = [
        (label, res, dims) for label, res in pairs if (dims := compute_friedman_ranks_by_ndim(res.stats))
    ]
    if not dim_entries:
        return
    p_headers = PREFIX_HEADERS if multi else []
    p_aligns = PREFIX_ALIGNS if multi else []
    p_fmts: list[str | None] = PREFIX_FMTS if multi else []
    ws.append([])
    ws.append(["Per-Dimension Friedman Rankings"])
    ws.cell(row=ws.max_row, column=1).font = BOLD
    two = len(pairs[0][1].friedman_ranks) == 2
    stat_headers = ["W_Statistic", "p_Value"] if two else ["Chi2_F", "p_Value_Chi2"]
    headers = [*p_headers, "Dimension", "Rank", "Algorithm", "Friedman Mean Rank", *stat_headers]
    ws.append(headers)
    style_header(ws, ws.max_row, len(headers))
    aligns = [*p_aligns, *([CENTER] * 6)]
    fmts: list[str | None] = [*p_fmts, "#,##0", "#,##0", None, "0.000", "0.000", "0.000E+00"]
    for label, res, dims in dim_entries:
        prefix = profile_prefix(label, res) if multi else []
        dim_tests = compute_friedman_test_by_ndim(res.stats)
        for dim, ranks_dict in sorted(dims.items()):
            ft_dim = dim_tests.get(dim)
            chi2_val = sanitize(ft_dim.chi2_f) if ft_dim is not None else None
            p_val = sanitize(ft_dim.p_value_chi2) if ft_dim is not None else None
            for rank_pos, algo, avg_r in _positions(ranks_dict):
                ws.append([*prefix, dim, rank_pos, algo, sanitize(avg_r), chi2_val, p_val])
                _style_ranked_row(
                    ws,
                    ws.max_row,
                    aligns,
                    fmts,
                    is_ref=algo == ref_algo,
                    is_best=rank_pos == 1,
                    highlight=highlight,
                )


def _write_posthoc(
    ws: Worksheet,
    pairs: list[tuple[str, BenchmarkResult]],
    ref_algo: str,
    highlight: Highlight,
    *,
    multi: bool,
) -> None:
    ph_entries = [
        (label, res, rows)
        for label, res in pairs
        if (rows := compute_friedman_posthoc(res.stats, ref_algo, res.friedman_ranks))
    ]
    if not ph_entries:
        return
    p_headers = PREFIX_HEADERS if multi else []
    p_aligns = PREFIX_ALIGNS if multi else []
    p_fmts: list[str | None] = PREFIX_FMTS if multi else []
    ws.append([])
    ws.append([f"Friedman Post-Hoc z-test, Holm-adjusted, alpha=0.05 (reference: {ref_algo})"])
    ws.cell(row=ws.max_row, column=1).font = BOLD
    headers = [
        *p_headers,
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
    aligns = [*p_aligns, LEFT, RIGHT, RIGHT, RIGHT, RIGHT, RIGHT, CENTER]
    fmts: list[str | None] = [*p_fmts, None, "0.000", "0.000", "0.000", "0.000E+00", "0.000E+00", None]
    for label, res, rows in ph_entries:
        prefix = profile_prefix(label, res) if multi else []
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
            # green only when the difference favours the reference
            if prow["significant"] and cast("float", prow["rank_algo"]) > cast("float", prow["rank_ref"]):
                sig_cell = ws.cell(row=rr, column=len(headers))
                font, fill = best_style(highlight)
                if font:
                    sig_cell.font = font
                if fill:
                    sig_cell.fill = fill


def write(
    wb: Workbook, pairs: list[tuple[str, BenchmarkResult]], ref_algo: str, *, highlight: Highlight
) -> set[int]:
    """Write sheet 2; returns rows the column-autowidth pass must ignore."""
    multi = len(pairs) > 1
    ws = cast("Worksheet", wb.create_sheet(title="Statistical Rankings"))
    ws.freeze_panes = "E5" if multi else "A5"
    _write_title(ws)
    _write_average_ranks(ws, pairs, ref_algo, highlight, multi=multi)
    _write_omnibus(ws, pairs, multi=multi)
    _write_category_ranks(ws, pairs, ref_algo, highlight, multi=multi)
    _write_dimension_ranks(ws, pairs, ref_algo, highlight, multi=multi)
    _write_posthoc(ws, pairs, ref_algo, highlight, multi=multi)
    return {1, 2}
