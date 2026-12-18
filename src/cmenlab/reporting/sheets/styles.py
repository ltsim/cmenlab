"""Shared openpyxl styles and row/cell helpers for every worksheet writer."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import numpy as np
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

if TYPE_CHECKING:
    from openpyxl.worksheet.worksheet import Worksheet

    from cmenlab.benchmarking.runner import BenchmarkResult

TITLE = Font(name="Calibri", size=14, bold=True, color="1F497D")
HEADER = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
BOLD = Font(name="Calibri", size=10, bold=True)
REGULAR = Font(name="Calibri", size=10)
BEST = Font(name="Calibri", size=10, bold=True, color="006100")
NOTE = Font(name="Calibri", size=10, italic=True)
FOOTNOTE = Font(name="Calibri", size=9, italic=True)

FILL_HEADER = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
FILL_SUB = PatternFill(start_color="DCE6F1", end_color="DCE6F1", fill_type="solid")
FILL_BEST = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")

_side = Side(style="thin", color="D9D9D9")
BORDER = Border(left=_side, right=_side, top=_side, bottom=_side)

CENTER = Alignment(horizontal="center", vertical="center")
LEFT = Alignment(horizontal="left", vertical="center")
RIGHT = Alignment(horizontal="right", vertical="center")
WRAP = Alignment(horizontal="left", vertical="center", wrap_text=True)

PREFIX_HEADERS = ["Profile", "Dim", "Epoch", "Pop_Size"]
PREFIX_ALIGNS = [LEFT, CENTER, CENTER, CENTER]
PREFIX_FMTS: list[str | None] = [None, "#,##0", "#,##0", "#,##0"]


def profile_prefix(label: str, result: BenchmarkResult) -> list[object]:
    """Leading ``(Profile, Dim, Epoch, Pop_Size)`` values shared by multi-profile tables."""
    ndim = result.config.get("ndim")
    if isinstance(ndim, int) and not isinstance(ndim, bool):
        dim: int | str = ndim
    else:
        dims = {st.ndim for algo_dict in result.stats.values() for st in algo_dict.values()}
        dim = next(iter(dims)) if len(dims) == 1 else ",".join(str(d) for d in sorted(dims)) if dims else ""
    return [label, dim, sanitize(result.config.get("epoch")), sanitize(result.config.get("pop_size"))]


Highlight = Literal["both", "bold", "fill"]


def best_style(highlight: Highlight) -> tuple[Font | None, PatternFill | None]:
    """Font and fill that mark a best value: bold green text, green background, or both."""
    font = {"both": BEST, "bold": BOLD, "fill": None}[highlight]
    return font, None if highlight == "bold" else FILL_BEST


def add_table(ws: Worksheet, name: str, header_row: int, last_row: int, ncols: int) -> None:
    """Native Excel table (filters, sorting, structured references); skipped when there are no rows."""
    if last_row <= header_row:
        return
    seen: set[str] = set()
    for ci in range(1, ncols + 1):  # Excel requires headers unique ignoring case
        cell = ws.cell(row=header_row, column=ci)
        base = title = str(cell.value)
        n = 2
        while title.lower() in seen:
            title, n = f"{base}_{n}", n + 1
        cell.value = title
        seen.add(title.lower())
    table = Table(displayName=name, ref=f"A{header_row}:{get_column_letter(ncols)}{last_row}")
    table.tableStyleInfo = TableStyleInfo(name="TableStyleLight1", showRowStripes=True)
    ws.add_table(table)


def sanitize(val: object) -> object:
    """Convert NaN/Inf floats into Excel-safe values so openpyxl never writes <v />."""
    if val is None:
        return None
    if isinstance(val, (int, float, np.integer, np.floating)):
        fval = float(val)
        if math.isnan(fval):
            return None
        if math.isinf(fval):
            return "∞" if fval > 0 else "-∞"
        return int(val) if isinstance(val, (int, np.integer)) else fval
    return val


def style_header(ws: Worksheet, row: int, ncols: int) -> None:
    for ci in range(1, ncols + 1):
        c = ws.cell(row=row, column=ci)
        c.font, c.fill, c.alignment = HEADER, FILL_HEADER, CENTER


def style_body(  # noqa: PLR0913, PLR0917  # row, aligns, fmts, font and fill are all needed
    ws: Worksheet,
    row: int,
    aligns: list[Alignment],
    fmts: list[str | None] | None = None,
    font: Font = REGULAR,
    fill: PatternFill | None = None,
) -> None:
    """Style one body row.

    ``aligns[i]`` / ``fmts[i]`` apply to column i+1; formats only touch numeric cells.
    """
    for ci, align in enumerate(aligns, start=1):
        c = ws.cell(row=row, column=ci)
        c.font, c.border, c.alignment = font, BORDER, align
        if fill is not None:
            c.fill = fill
        fmt = fmts[ci - 1] if fmts is not None and len(fmts) > 0 else None
        if fmt is not None and fmt != "" and isinstance(c.value, (int, float)):
            c.number_format = fmt
