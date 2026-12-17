"""Charts sheet: native Excel charts over cells already written by the rankings and convergence sheets."""

from __future__ import annotations

from itertools import groupby
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast

from openpyxl.chart import BarChart, Reference, ScatterChart, Series
from openpyxl.utils import get_column_letter

from cmenlab.reporting.sheets.styles import BOLD

if TYPE_CHECKING:
    import pandas as pd
    from openpyxl import Workbook
    from openpyxl.worksheet.worksheet import Worksheet

    from cmenlab.benchmarking.runner import BenchmarkResult

ChartKind = Literal["ranking", "convergence", "diversity", "exploration", "ecdf"]
CHART_KINDS: tuple[ChartKind, ...] = ("ranking", "convergence", "diversity", "exploration")

# Columns of "Convergence Trajectories" (1-based)
EPOCH, NFE, FITNESS, DIVERSITY, EXPLORATION, EXPLOITATION = 3, 4, 5, 6, 7, 8
RANK_HEADER_ROW = 4  # of "Statistical Rankings"
BLOCK_ROWS = 17  # one chart row plus its problem label
BLOCK_COLS = 10

Span: TypeAlias = tuple[str, int, int]  # algorithm, first row, last row


def _spans(ws: Worksheet) -> dict[str, list[Span]]:
    """Contiguous row ranges per problem and algorithm in the convergence sheet."""
    rows = enumerate(ws.iter_rows(min_row=2, max_col=2, values_only=True), start=2)
    found: dict[str, list[Span]] = {}
    for (problem, algo), group in groupby(rows, key=lambda item: (str(item[1][0]), str(item[1][1]))):
        numbers = [number for number, _ in group]
        found.setdefault(problem, []).append((algo, numbers[0], numbers[-1]))
    return found


def _show(chart: BarChart | ScatterChart, title: str, x_title: str, y_title: str) -> None:
    x_axis: Any = chart.x_axis
    y_axis: Any = chart.y_axis
    chart.title, x_axis.title, y_axis.title = title, x_title, y_title
    x_axis.delete = y_axis.delete = False  # openpyxl hides both axes by default
    x_axis.tickLblPos = "low"  # keep labels under the plot when the values are negative
    chart.width, chart.height = 16, 7.5


def _lines(data: Worksheet, series: list[tuple[str, int, Span]], x_col: int) -> ScatterChart:
    """One line per (label, y column, row span)."""
    chart = ScatterChart()
    chart.scatterStyle = "lineMarker"
    for label, y_col, (_, first, last) in series:
        line = Series(
            Reference(data, min_col=y_col, min_row=first, max_row=last),
            Reference(data, min_col=x_col, min_row=first, max_row=last),
            title=label,
        )
        line.marker.symbol = "none"
        line.smooth = False
        chart.series.append(line)
    return chart


def _positive(data: Worksheet, spans: list[Span]) -> bool:
    values = (data.cell(row=r, column=FITNESS).value for _, a, b in spans for r in range(a, b + 1))
    return all(isinstance(v, (int, float)) and v > 0 for v in values)


def _problem_charts(
    data: Worksheet, problem: str, spans: list[Span], kinds: tuple[ChartKind, ...]
) -> list[ScatterChart]:
    charts: list[ScatterChart] = []
    if "convergence" in kinds:
        x_col = NFE if data.cell(row=spans[0][1], column=NFE).value is not None else EPOCH
        chart = _lines(data, [(span[0], FITNESS, span) for span in spans], x_col)
        _show(chart, f"{problem} - Convergence", "NFE" if x_col == NFE else "Epoch", "Mean best fitness")
        if _positive(data, spans):
            y_axis: Any = chart.y_axis
            y_axis.scaling.logBase = 10
        charts.append(chart)
    if "diversity" in kinds:
        chart = _lines(data, [(span[0], DIVERSITY, span) for span in spans], EPOCH)
        _show(chart, f"{problem} - Diversity", "Epoch", "Mean diversity")
        charts.append(chart)
    if "exploration" in kinds:
        for span in spans:
            pair = [("Exploration %", EXPLORATION, span), ("Exploitation %", EXPLOITATION, span)]
            chart = _lines(data, pair, EPOCH)
            _show(chart, f"{problem} - {span[0]} exploration/exploitation", "Epoch", "%")
            charts.append(chart)
    return charts


def _ranking_chart(ranks: Worksheet, n_algorithms: int) -> BarChart:
    chart = BarChart()
    last = RANK_HEADER_ROW + n_algorithms
    chart.add_data(Reference(ranks, min_col=3, min_row=RANK_HEADER_ROW, max_row=last), titles_from_data=True)
    chart.set_categories(Reference(ranks, min_col=2, min_row=RANK_HEADER_ROW + 1, max_row=last))
    chart.legend = None
    _show(chart, "Friedman mean rank (lower is better)", "Algorithm", "Mean rank")
    return chart


def _add_ecdf(ws: Worksheet, ecdf_df: pd.DataFrame, anchor_row: int, data_row: int) -> None:
    """Write the ECDF table at ``data_row`` and place the ScatterChart at ``A{anchor_row}``."""
    ws.cell(row=data_row, column=1, value="Algorithm").font = BOLD
    ws.cell(row=data_row, column=2, value="NFE").font = BOLD
    ws.cell(row=data_row, column=3, value="ECDF").font = BOLD
    cur = data_row + 1
    series: list[tuple[str, int, Span]] = []
    for algo, grp in ecdf_df.groupby("algorithm", sort=False):
        first = cur
        for nfe, val in grp[["nfe", "ecdf"]].itertuples(index=False, name=None):
            ws.cell(row=cur, column=1, value=str(algo))
            ws.cell(row=cur, column=2, value=float(nfe))
            ws.cell(row=cur, column=3, value=float(val))
            cur += 1
        series.append((str(algo), 3, (str(algo), first, cur - 1)))
    chart = _lines(ws, series, 2)
    _show(chart, "ECDF", "NFE", "Proportion of targets reached")
    ws.add_chart(chart, f"A{anchor_row}")


def write(
    wb: Workbook, n_algorithms: int, kinds: tuple[ChartKind, ...], result: BenchmarkResult | None = None
) -> None:
    """Add the "Charts" sheet; nothing is added when no requested chart has data."""
    data = wb["Convergence Trajectories"] if "Convergence Trajectories" in wb.sheetnames else None
    ranking = _ranking_chart(wb["Statistical Rankings"], n_algorithms) if "ranking" in kinds else None
    ecdf_df: pd.DataFrame | None = None
    if "ecdf" in kinds and result is not None:
        from cmenlab.frames import ecdf_frame  # noqa: PLC0415  # frames imports reporting._meta

        df = ecdf_frame(result)
        ecdf_df = None if df.empty else df
    blocks = (
        [
            (problem, charts)
            for problem, spans in _spans(data).items()
            if (charts := _problem_charts(data, problem, spans, kinds))
        ]
        if data is not None
        else []
    )
    if (ranking is None or not n_algorithms) and not blocks and ecdf_df is None:
        return
    ws = cast("Worksheet", wb.create_sheet(title="Charts"))
    row = 1
    if ranking is not None and n_algorithms:
        ws.add_chart(ranking, "A1")
        row += BLOCK_ROWS
    ecdf_anchor = row if ecdf_df is not None else 0
    if ecdf_df is not None:
        row += BLOCK_ROWS
    for problem, charts in blocks:
        ws.cell(row=row, column=1, value=problem).font = BOLD
        for i, chart in enumerate(charts):
            ws.add_chart(chart, f"{get_column_letter(1 + i * BLOCK_COLS)}{row + 1}")
        row += BLOCK_ROWS
    if ecdf_df is not None:
        _add_ecdf(ws, ecdf_df, ecdf_anchor, row)
