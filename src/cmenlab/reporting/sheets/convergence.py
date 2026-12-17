"""Sheet 5: epoch-by-epoch mean fitness, diversity and exploration/exploitation trajectories (sampled)."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np

from cmenlab.reporting.sheets.styles import (
    CENTER,
    LEFT,
    RIGHT,
    add_table,
    sanitize,
    style_body,
    style_header,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from openpyxl import Workbook
    from openpyxl.worksheet.worksheet import Worksheet

    from cmenlab.benchmarking.metrics import ProblemAlgorithmStats
    from cmenlab.benchmarking.runner import BenchmarkResult

HEADERS = [
    "Problem",
    "Algorithm",
    "Epoch",
    "NFE",
    "Mean_Best_Fitness",
    "Mean_Diversity",
    "Exploration_%",
    "Exploitation_%",
]
ALIGNS = [LEFT, CENTER, RIGHT, RIGHT, RIGHT, RIGHT, RIGHT, RIGHT]
FMTS = [None, None, "#,##0", "#,##0", "0.000E+00", "0.000E+00", "0.00", "0.00"]
SAMPLES = 25


def _trajectory_rows(prob_name: str, algo_name: str, st: ProblemAlgorithmStats) -> Iterator[list[object]]:
    conv_len = len(st.mean_convergence)
    for idx in np.linspace(0, conv_len - 1, min(SAMPLES, conv_len), dtype=int):
        nfe_val = st.mean_nfe_trajectory[idx] if idx < len(st.mean_nfe_trajectory) else float("nan")
        div_val = st.diversity_trajectory[idx] if idx < len(st.diversity_trajectory) else float("nan")
        exp_val = st.exploration_trajectory[idx] if idx < len(st.exploration_trajectory) else float("nan")
        ept_val = st.exploitation_trajectory[idx] if idx < len(st.exploitation_trajectory) else float("nan")
        yield [
            prob_name,
            algo_name,
            int(idx) + 1,
            sanitize(nfe_val),
            sanitize(st.mean_convergence[idx]),
            sanitize(div_val),
            sanitize(exp_val),
            sanitize(ept_val),
        ]


# ref_algo is unused here; it is kept because every sheet writer shares the (wb, result, ref_algo) signature.
def write(wb: Workbook, result: BenchmarkResult, _ref_algo: str) -> set[int]:
    ws = cast("Worksheet", wb.create_sheet(title="Convergence Trajectories"))
    ws.freeze_panes = "A2"
    ws.append(HEADERS)
    style_header(ws, 1, len(HEADERS))

    for prob_name, algo_dict in result.stats.items():
        for algo_name, st in algo_dict.items():
            if not st.mean_convergence:
                continue
            for row in _trajectory_rows(prob_name, algo_name, st):
                ws.append(row)
                style_body(ws, ws.max_row, ALIGNS, FMTS)

    add_table(ws, "tblConvergence", 1, ws.max_row, len(HEADERS))
    return set()
