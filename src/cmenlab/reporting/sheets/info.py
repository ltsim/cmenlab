"""Sheet 6: run metadata (date, git state, package versions) and configuration settings."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, cast

from cmenlab.reporting._meta import git_dirty, git_sha, pkg_version
from cmenlab.reporting.sheets.styles import (
    BOLD,
    BORDER,
    CENTER,
    LEFT,
    PREFIX_ALIGNS,
    PREFIX_FMTS,
    PREFIX_HEADERS,
    REGULAR,
    WRAP,
    profile_prefix,
    sanitize,
    style_body,
    style_header,
)

if TYPE_CHECKING:
    from openpyxl import Workbook
    from openpyxl.worksheet.worksheet import Worksheet

    from cmenlab.benchmarking.runner import BenchmarkResult

INFO_VALUE_WIDTH = 55  # applied by the assembler after its autowidth pass, which would otherwise overwrite it


def _format_stop(stop: object, *, short: bool = False) -> str:
    """``{"max_fe": 5000}`` -> ``max_fe=5000``; an empty rule set means exact NFE."""
    if isinstance(stop, Mapping):
        if not stop:
            return "none (exact NFE)" if short else "none (exact NFE = (epoch + 1) x pop_size)"
        return ", ".join(f"{key}={stop[key]}" for key in sorted(stop, key=str))
    return str(stop)


def write(wb: Workbook, pairs: list[tuple[str, BenchmarkResult]], ref_algo: str) -> set[int]:
    ws = cast("Worksheet", wb.create_sheet(title="Benchmark Info"))
    ws.append(["Setting", "Value"])
    style_header(ws, 1, 2)

    cfg = pairs[0][1].config
    algorithms = list(cast("list[str]", cfg.get("algorithms", [])))
    info_data: list[tuple[str, object]] = [
        ("Date & Time", datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")),
        ("Suite", cfg.get("suite", "Custom")),
        ("Benchmark Kind", str(cfg.get("kind", "continuous"))),
        *([("Dimension (ndim)", str(cfg["ndim"]))] if cfg.get("ndim") is not None else []),
        ("Epochs", cfg.get("epoch")),
        ("Population Size", cfg.get("pop_size")),
        ("Number of Trials", cfg.get("n_trials")),
        ("Seed Base", cfg.get("seed_base", 42)),
        ("Error Tolerance (tol)", cfg.get("tol", 1e-8)),
        ("Feasibility Tolerance (feas_tol)", cfg.get("feas_tol", 1e-6)),
        ("Evaluated Algorithms", ", ".join(algorithms)),
        ("Number of Problems", cfg.get("n_problems")),
        ("Reference Algorithm", ref_algo),
        ("Competitor Algorithms", ", ".join(a for a in algorithms if a != ref_algo) or "(none)"),
        ("Git SHA", git_sha()),
        ("Git Dirty", git_dirty()),
        ("cmenlab Version", pkg_version("cmenlab")),
        ("cmenpy Version", pkg_version("cmenpy")),
        ("menzoo Version", pkg_version("menzoo")),
        ("numba Version", pkg_version("numba")),
        ("opfunu-core Version", pkg_version("opfunu-core")),
        ("enoppy-core Version", pkg_version("enoppy-core")),
        ("numpy Version", pkg_version("numpy")),
        ("scipy Version", pkg_version("scipy")),
        (
            "Diversity Metric",
            (
                "Dimension-wise median L1 (Hussain et al., 2019): "
                "mean(|x - median(x)|); Exploration% = 100 * D(t) / max(D)"
            ),
        ),
        (
            "Constraint Handling",
            (
                "Enoppy amend_position + penalty objective; "
                "CV = sum(max(0, g)) + sum(max(0, |h| - 1e-6)); feasible iff CV <= feas_tol"
            ),
        ),
        ("Per-Trial Exports", "trial_results.csv, ecdf.csv, convergence/<problem>.csv"),
    ]
    if "stop" in cfg:  # appended last so the existing rows keep their positions
        info_data.append(("Stop Criteria", _format_stop(cfg["stop"])))
    for idx, (k, v) in enumerate(info_data, start=2):
        ws.append([k, sanitize(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)])
        c1 = ws.cell(row=idx, column=1)
        c1.font, c1.border, c1.alignment = BOLD, BORDER, LEFT
        c2 = ws.cell(row=idx, column=2)
        c2.font, c2.border, c2.alignment = REGULAR, BORDER, WRAP

    if len(pairs) <= 1:
        return set()
    ws.append([])
    ws.append(["Profiles"])
    title_row = ws.max_row
    ws.cell(row=title_row, column=1).font = BOLD
    headers = [*PREFIX_HEADERS, "Suite", "Kind", "n_trials", "n_problems", "Stop"]
    ws.append(headers)
    style_header(ws, ws.max_row, len(headers))
    aligns = [*PREFIX_ALIGNS, LEFT, CENTER, CENTER, CENTER, LEFT]
    fmts: list[str | None] = [*PREFIX_FMTS, None, None, "#,##0", "#,##0", None]
    for label, res in pairs:
        rcfg = res.config
        ws.append(
            [
                *profile_prefix(label, res),
                rcfg.get("suite", "Custom"),
                str(rcfg.get("kind", "continuous")),
                sanitize(rcfg.get("n_trials")),
                sanitize(rcfg.get("n_problems")),
                _format_stop(rcfg.get("stop", {}), short=True),
            ]
        )
        style_body(ws, ws.max_row, aligns, fmts)
    return {title_row}
