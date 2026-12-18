"""Sheet 1: Summary Comparison - numeric problem x algorithm table with live Excel formulas."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, cast

from openpyxl.formatting.rule import FormulaRule
from openpyxl.utils import get_column_letter

from cmenlab.reporting.sheets.styles import (
    BOLD,
    BORDER,
    CENTER,
    FILL_SUB,
    FOOTNOTE,
    LEFT,
    NOTE,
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
    from openpyxl.worksheet.worksheet import Worksheet

    from cmenlab.benchmarking.runner import BenchmarkResult

HEADER_ROW = 4
FIRST_DATA_ROW = 5
FIXED_HEADERS = ["Problem", "Category", "Dim", "Sense"]
SIGN_VALUE = {"+": 1, "=": 0, "-": -1}
SIGN_FORMAT = '"+";"-";"="'  # sections: positive;negative;zero
SCI = "0.000E+00"


class _Layout:
    """Column letters of each block: Mean, Std and Rank per algorithm, then raw and Holm signs per rival."""

    def __init__(self, algorithms: list[str], ref_algo: str, *, multi: bool) -> None:
        self.multi = multi
        self.algorithms = algorithms
        self.rivals = [a for a in algorithms if a != ref_algo]
        self.fixed = ["Profile", *FIXED_HEADERS] if multi else FIXED_HEADERS
        self.sense_col = get_column_letter(len(self.fixed))
        self.headers = [
            *self.fixed,
            *(f"{a} Mean" for a in algorithms),
            *(f"{a} Std" for a in algorithms),
            *(f"{a} Rank" for a in algorithms),
            *(f"{a} Sig" for a in self.rivals),
            *(f"{a} Sig Holm" for a in self.rivals),
        ]
        n, first = len(algorithms), len(self.fixed) + 1
        self.mean = {a: get_column_letter(first + i) for i, a in enumerate(algorithms)}
        self.rank = {a: get_column_letter(first + 2 * n + i) for i, a in enumerate(algorithms)}
        self.sig = {a: get_column_letter(first + 3 * n + i) for i, a in enumerate(self.rivals)}
        self.sig_holm = {
            a: get_column_letter(first + 3 * n + len(self.rivals) + i) for i, a in enumerate(self.rivals)
        }
        self.mean_first = get_column_letter(first)
        self.mean_last = get_column_letter(first + max(n, 1) - 1)


def _write_title(ws: Worksheet, n_trials: object) -> None:
    ws.append(["cmenlab Benchmark - Algorithm Performance Comparison"])
    ws.cell(row=1, column=1).font = TITLE
    generated = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    subtitle = (
        f"Generated on {generated} | Mean and sample standard deviation of final fitness over "
        f"{n_trials} independent runs | Sense: min = lower is better, max = higher is better"
    )
    ws.append([subtitle])
    ws.cell(row=2, column=1).font = NOTE
    ws.append([])


def _rank_formula(layout: _Layout, algo: str, row: int) -> str:
    """Average rank in the row, tying within 1e-12 like the Python ranks; a non-numeric mean ranks last."""
    cell = f"{layout.mean[algo]}{row}"
    block = f"${layout.mean_first}{row}:${layout.mean_last}{row}"

    def count(condition: str) -> str:
        return f"SUMPRODUCT(ISNUMBER({block})*{condition})"

    better = (
        f'IF(${layout.sense_col}{row}="max",'
        f"{count(f'({block}>{cell}+1E-12)')},"
        f"{count(f'({block}<{cell}-1E-12)')})"
    )
    ties = count(f"({block}>={cell}-1E-12)*({block}<={cell}+1E-12)")
    return f"=IF(ISNUMBER({cell}),1+{better}+({ties}-1)/2,{len(layout.algorithms)})"


def _write_problem_rows(ws: Worksheet, pairs: list[tuple[str, BenchmarkResult]], layout: _Layout) -> int:
    """Write one row per (profile, problem); returns the next free row."""
    n, r = len(layout.algorithms), len(layout.rivals)
    n_left = 2 if layout.multi else 1
    aligns = [*([LEFT] * n_left), *([CENTER] * (len(layout.headers) - n_left))]
    fmts: list[str | None] = [
        *([] if not layout.multi else [None]),
        None,
        None,
        "#,##0",
        None,
        *([SCI] * 2 * n),
        *([None] * n),
        *([None] * 2 * r),
    ]
    row = FIRST_DATA_ROW
    for label, result in pairs:
        for prob_name, algo_dict in result.stats.items():
            if not algo_dict:
                continue
            first = next(iter(algo_dict.values()))
            comps = result.wilcoxon_results.get(prob_name, {})
            stats = [algo_dict.get(a) for a in layout.algorithms]
            ws.append(
                [
                    *([label] if layout.multi else []),
                    prob_name,
                    first.problem_category,
                    sanitize(first.ndim),
                    "max" if first.maximize else "min",
                    *(sanitize(st.mean) if st else None for st in stats),
                    *(sanitize(st.std) if st else None for st in stats),
                    *(_rank_formula(layout, a, row) for a in layout.algorithms),
                    *(SIGN_VALUE[comps[a].sign] if a in comps else 0 for a in layout.rivals),
                    *(SIGN_VALUE[comps[a].sign_holm] if a in comps else 0 for a in layout.rivals),
                ]
            )
            style_body(ws, row, aligns, fmts)
            for letter in layout.rank.values():
                ws[f"{letter}{row}"].number_format = "0.0"
            for letter in [*layout.sig.values(), *layout.sig_holm.values()]:
                ws[f"{letter}{row}"].number_format = SIGN_FORMAT
            row += 1
    return row


def _highlight_best(ws: Worksheet, layout: _Layout, last_row: int, highlight: Highlight) -> None:
    """Conditional format on the best Mean of each row, so it follows edits made in Excel."""
    top = f"{layout.mean_first}{FIRST_DATA_ROW}"
    block = f"${layout.mean_first}{FIRST_DATA_ROW}:${layout.mean_last}{FIRST_DATA_ROW}"
    formula = (
        f'AND(ISNUMBER({top}),IF(${layout.sense_col}{FIRST_DATA_ROW}="max",'
        f"{top}>=MAX({block})-1E-12,{top}<=MIN({block})+1E-12))"
    )
    font, fill = best_style(highlight)
    ws.conditional_formatting.add(
        f"{top}:{layout.mean_last}{last_row}", FormulaRule(formula=[formula], font=font, fill=fill)
    )


def _wtl_formula(letter: str, last_row: int) -> str:
    rng = f"{letter}{FIRST_DATA_ROW}:{letter}{last_row}"
    wins, losses = f"COUNTIF({rng},1)", f"COUNTIF({rng},-1)"
    return f'={wins}&" / "&(ROWS({rng})-{wins}-{losses})&" / "&{losses}'


def _write_footer(ws: Worksheet, layout: _Layout, ref_algo: str, last_row: int) -> int:
    """Live summary rows under the table, one value per algorithm; returns the last row written."""

    def column(letters: dict[str, str]) -> list[str]:
        return [
            _wtl_formula(letters[a], last_row) if a in letters else "Reference" for a in layout.algorithms
        ]

    def over_ranks(function: str, suffix: str = "") -> list[str]:
        return [
            f"={function}({layout.rank[a]}{FIRST_DATA_ROW}:{layout.rank[a]}{last_row}{suffix})"
            for a in layout.algorithms
        ]

    rows = [
        (f"{ref_algo} vs competitor W/T/L (Raw)", column(layout.sig), None),
        (f"{ref_algo} vs competitor W/T/L (Holm)", column(layout.sig_holm), None),
        ("Problems where uniquely best", over_ranks("COUNTIF", ",1"), "#,##0"),
        ("Friedman mean rank", over_ranks("AVERAGE"), "0.000"),
    ]
    n_fixed = len(layout.fixed)
    row = last_row + 1
    for label, values, fmt in rows:
        row += 1
        for ci, value in enumerate([label, *([None] * (n_fixed - 1)), *values], start=1):
            cell = ws.cell(row=row, column=ci, value=value)
            cell.font, cell.fill, cell.border = BOLD, FILL_SUB, BORDER
            cell.alignment = LEFT if ci == 1 else CENTER
            if fmt is not None and fmt != "" and ci > n_fixed:
                cell.number_format = fmt
    return row


def _write_footnote(ws: Worksheet, ref_algo: str, row: int, ncols: int, *, multi: bool) -> None:
    scope = "profile" if multi else "dimension"
    extra = "" if multi else "At least 4 runs per algorithm are needed for significance, more after Holm. "
    cell = ws.cell(
        row=row,
        column=1,
        value=(
            f"Note: Wilcoxon rank-sum test (two-sided, Mann-Whitney U) of {ref_algo} against each "
            f"competitor, alpha=0.05. (+) {ref_algo} significantly better, (-) {ref_algo} significantly "
            f"worse, (=) no significant difference. Holm columns are adjusted over all problem-competitor "
            f"tests of the same {scope}. {extra}The highlighted Mean is the best of its row."
        ),
    )
    cell.font, cell.alignment = FOOTNOTE, WRAP
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=max(ncols, 8))
    ws.row_dimensions[row].height = 45


def write(
    wb: Workbook, pairs: list[tuple[str, BenchmarkResult]], ref_algo: str, *, highlight: Highlight
) -> set[int]:
    """Write sheet 1; returns rows the column-autowidth pass must ignore."""
    multi = len(pairs) > 1
    algorithms = list(
        dict.fromkeys(
            algo for _, res in pairs for algo in cast("list[str]", res.config.get("algorithms", []))
        )
    )
    layout = _Layout(algorithms, ref_algo, multi=multi)
    ws = cast("Worksheet", wb.create_sheet(title="Summary Comparison"))
    ws.freeze_panes = f"{get_column_letter(len(layout.fixed) + 1)}{FIRST_DATA_ROW}"
    trials_set = {res.config.get("n_trials", "N/A") for _, res in pairs}
    n_trials = next(iter(trials_set)) if len(trials_set) == 1 else "varies"
    _write_title(ws, n_trials)
    ws.append(layout.headers)
    style_header(ws, HEADER_ROW, len(layout.headers))
    next_row = _write_problem_rows(ws, pairs, layout)
    if next_row == FIRST_DATA_ROW:
        return {1, 2}
    last_row = next_row - 1
    add_table(ws, "tblSummary", HEADER_ROW, last_row, len(layout.headers))
    _highlight_best(ws, layout, last_row, highlight)
    footnote_row = _write_footer(ws, layout, ref_algo, last_row) + 2
    _write_footnote(ws, ref_algo, footnote_row, len(layout.headers), multi=multi)
    return {1, 2, *range(last_row + 2, footnote_row + 1)}
