"""Excel workbook assembler: runs each worksheet writer, then fits column widths.

``export_benchmark_to_excel`` writes everything into one workbook; ``export_benchmark_report`` splits it into
a small ``summary.xlsx``, a ``details.xlsx`` and one convergence CSV per problem.
"""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias, get_args

import openpyxl
from openpyxl.utils import get_column_letter

from cmenlab.reporting._meta import ref_algorithm
from cmenlab.reporting._profiles import as_result_list, labelled
from cmenlab.reporting.sheets import charts as charts_sheet
from cmenlab.reporting.sheets import convergence, details, info, rankings, summary, wilcoxon
from cmenlab.reporting.sheets.charts import CHART_KINDS, ChartKind
from cmenlab.reporting.sheets.styles import PREFIX_HEADERS, Highlight, profile_prefix

if TYPE_CHECKING:
    from openpyxl import Workbook

    from cmenlab.benchmarking.metrics import ProblemAlgorithmStats
    from cmenlab.benchmarking.runner import BenchmarkResult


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


_SheetWriter: TypeAlias = "Callable[[Workbook, list[tuple[str, BenchmarkResult]], str], set[int]]"


def _save(
    pairs: list[tuple[str, BenchmarkResult]],
    out_file: Path,
    writers: Sequence[_SheetWriter],
    charts: tuple[ChartKind, ...] = (),
) -> Path:
    """Run ``writers`` into a new workbook, fit columns, add single-profile charts and save."""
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
    if len(pairs) == 1 and charts:
        single = pairs[0][1]
        charts_sheet.write(wb, len(single.friedman_ranks), charts, result=single)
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


def _write_convergence_csvs(pairs: list[tuple[str, BenchmarkResult]], out_dir: Path) -> Path:
    """One CSV per problem with every epoch of every algorithm (the workbook samples 25 points)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    multi = len(pairs) > 1
    by_problem: dict[str, list[tuple[str, BenchmarkResult, dict[str, ProblemAlgorithmStats]]]] = {}
    for label, res in pairs:
        for problem, algo_dict in res.stats.items():
            by_problem.setdefault(problem, []).append((label, res, algo_dict))
    header = [
        *(PREFIX_HEADERS if multi else []),
        "Algorithm",
        "Epoch",
        "NFE",
        "Mean_Best_Fitness",
        "Mean_Diversity",
        "Exploration_pct",
        "Exploitation_pct",
    ]
    for problem, entries in by_problem.items():
        with (out_dir / f"{_file_name(problem)}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for label, res, algo_dict in entries:
                _write_problem_conv_rows(
                    writer.writerow, algo_dict, profile_prefix(label, res) if multi else ()
                )
    return out_dir


def _normalize_results(
    result: BenchmarkResult | Sequence[BenchmarkResult],
) -> list[tuple[str, BenchmarkResult]]:
    if not isinstance(result, Sequence):
        return [("", result)]
    results = as_result_list(result)
    if not results:
        raise ValueError("result sequence must not be empty")
    return [("", results[0])] if len(results) == 1 else labelled(results)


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
    pairs = _normalize_results(result)
    return {
        "summary": _save(
            pairs, out_dir / "summary.xlsx", [*_summary_writers(highlight), info.write], ("ranking",)
        ),
        "details": _save(pairs, out_dir / "details.xlsx", [details.write]),
        "convergence": _write_convergence_csvs(pairs, out_dir / "convergence"),
    }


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
    pairs = _normalize_results(result)
    writers = [*_summary_writers(highlight), details.write, convergence.write, info.write]
    return _save(pairs, base, writers, tuple(charts))
