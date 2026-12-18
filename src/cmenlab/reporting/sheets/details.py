"""Sheet 4: extended per-algorithm statistics with population dynamics and Wilcoxon/Friedman columns."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from cmenlab.benchmarking.metrics import WilcoxonComparison
from cmenlab.reporting._meta import DETAIL_COLUMNS, extra_value_keys, has_stop_reasons, stop_reasons_text
from cmenlab.reporting.sheets.styles import (
    CENTER,
    LEFT,
    PREFIX_ALIGNS,
    PREFIX_FMTS,
    PREFIX_HEADERS,
    RIGHT,
    add_table,
    profile_prefix,
    sanitize,
    style_body,
    style_header,
)

if TYPE_CHECKING:
    from openpyxl import Workbook
    from openpyxl.worksheet.worksheet import Worksheet

    from cmenlab.benchmarking.metrics import ProblemAlgorithmStats
    from cmenlab.benchmarking.runner import BenchmarkResult

HEADERS = [
    "Problem",
    "Category",
    "Dimension",
    "Algorithm",
    "Trials",
    "f_global",
    *(header for header, _ in DETAIL_COLUMNS),
    "Friedman_Rank",
    "Wilcoxon_p",
    "Wilcoxon_sign",
    "Wilcoxon_p_Holm",
    "Wilcoxon_sign_holm",
]
CENTER_COLS = {
    "Category",
    "Dimension",
    "Algorithm",
    "Trials",
    "Stagnation_Epochs",
    "Wilcoxon_sign",
    "Wilcoxon_sign_holm",
}
FMT_MAP = {
    "Dimension": "#,##0",
    "Trials": "#,##0",
    "f_global": "0.000E+00",
    "Best": "0.000E+00",
    "Worst": "0.000E+00",
    "Mean": "0.000E+00",
    "Median": "0.000E+00",
    "Std": "0.000E+00",
    "IQR": "0.000E+00",
    "Err_Best": "0.000E+00",
    "Err_Mean": "0.000E+00",
    "Err_Median": "0.000E+00",
    "Err_Std": "0.000E+00",
    "Success_Rate_%": "0.00",
    "AUC_Norm": "0.000",
    "ECDF_AUC": "0.000",
    "NFE_to_Target": "#,##0",
    "ERT": "#,##0",
    "Pop_Std_Final": "0.000E+00",
    "X_Err_Mean": "0.000E+00",
    "Feas_Rate_%": "0.00",
    "Mean_CV": "0.000E+00",
    "Mean_Time_s": "0.000",
    "Mean_NFE": "#,##0",
    "Mean_Diversity": "0.000E+00",
    "Final_Diversity": "0.000E+00",
    "Exploration_%": "0.00",
    "Exploitation_%": "0.00",
    "Stagnation_Epochs": "#,##0",
    "Friedman_Rank": "0.000",
    "Wilcoxon_p": "0.000E+00",
    "Wilcoxon_p_Holm": "0.000E+00",
}
ALIGNS = [CENTER if h in CENTER_COLS else (LEFT if h == "Problem" else RIGHT) for h in HEADERS]
FMTS: list[str | None] = [FMT_MAP.get(h) for h in HEADERS]


STOP_HEADER = "Stop_Reasons"  # inserted before Friedman_Rank only when some cell recorded stop reasons


def _stats_row(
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


# ref_algo is unused here; it is kept because every sheet writer shares the (wb, pairs, ref_algo) signature.
def write(wb: Workbook, pairs: list[tuple[str, BenchmarkResult]], _ref_algo: str) -> set[int]:
    multi = len(pairs) > 1
    p_headers = PREFIX_HEADERS if multi else []
    p_aligns = PREFIX_ALIGNS if multi else []
    p_fmts: list[str | None] = PREFIX_FMTS if multi else []
    extras = sorted({key for _, res in pairs for key in extra_value_keys(res)})
    stops = any(has_stop_reasons(res) for _, res in pairs)
    at = HEADERS.index("Friedman_Rank")
    headers = [*p_headers, *HEADERS[:at], *([STOP_HEADER] if stops else []), *HEADERS[at:], *extras]
    ws = cast("Worksheet", wb.create_sheet(title="Detailed Metrics"))
    ws.freeze_panes = "E2"
    ws.append(headers)
    style_header(ws, 1, len(headers))

    # Built-in alignments/formats are positional; the optional column sits at `at`, before Friedman_Rank
    aligns = [*p_aligns, *ALIGNS[:at], *([LEFT] if stops else []), *ALIGNS[at:], *([RIGHT] * len(extras))]
    fmts: list[str | None] = [
        *p_fmts,
        *FMTS[:at],
        *([None] if stops else []),
        *FMTS[at:],
        *([None] * len(extras)),
    ]
    for label, res in pairs:
        prefix = profile_prefix(label, res) if multi else []
        for prob_name, algo_dict in res.stats.items():
            for algo_name, st in algo_dict.items():
                comp = res.wilcoxon_results.get(prob_name, {}).get(algo_name)
                f_rank = res.friedman_ranks.get(algo_name, float("nan"))
                ws.append([*prefix, *_stats_row(st, f_rank, comp, extras, stops=stops)])
                style_body(ws, ws.max_row, aligns, fmts)

    add_table(ws, "tblDetails", 1, ws.max_row, len(headers))
    return set()
