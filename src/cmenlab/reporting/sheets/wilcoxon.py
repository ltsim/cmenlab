"""Sheet 3: pairwise Wilcoxon comparisons of each baseline against the reference algorithm."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from cmenlab.benchmarking.metrics import WilcoxonComparison
from cmenlab.reporting.sheets.styles import (
    CENTER,
    LEFT,
    RIGHT,
    Highlight,
    add_table,
    best_style,
    sanitize,
    style_body,
    style_header,
)

if TYPE_CHECKING:
    from openpyxl import Workbook
    from openpyxl.worksheet.worksheet import Worksheet

    from cmenlab.benchmarking.runner import BenchmarkResult

ALIGNS = [LEFT, CENTER, RIGHT, RIGHT, RIGHT, RIGHT, RIGHT, RIGHT, RIGHT, RIGHT, CENTER, RIGHT, CENTER]
FMTS: list[str | None] = [
    None,
    None,
    "0.000E+00",
    "0.000E+00",
    "0.000E+00",
    "0.00",
    "0.000",
    "0.000",
    "0.000E+00",
    "0.000",
    None,
    "0.000E+00",
    None,
]


def _row(prob_name: str, algo_name: str, comp: object) -> list[object]:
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


def write(wb: Workbook, result: BenchmarkResult, ref_algo: str, *, highlight: Highlight) -> set[int]:
    ws = cast("Worksheet", wb.create_sheet(title="Wilcoxon Analysis"))
    ws.freeze_panes = "C2"
    headers = [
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

    for prob_name, algo_dict in result.wilcoxon_results.items():
        for algo_name, comp in algo_dict.items():
            if algo_name == ref_algo:
                continue
            data = _row(prob_name, algo_name, comp)
            ws.append(data)
            r = ws.max_row
            style_body(ws, r, ALIGNS, FMTS)
            for ci in (11, 13):
                if data[ci - 1] == "+":
                    cell = ws.cell(row=r, column=ci)
                    font, fill = best_style(highlight)
                    if font:
                        cell.font = font
                    if fill:
                        cell.fill = fill

    add_table(ws, "tblWilcoxon", 1, ws.max_row, len(headers))
    return set()
