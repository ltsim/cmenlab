"""Sheet 6: run metadata (date, git state, package versions) and configuration settings."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, cast

from cmenlab.reporting._meta import git_dirty, git_sha, pkg_version
from cmenlab.reporting.sheets.styles import (
    BOLD,
    BORDER,
    LEFT,
    REGULAR,
    WRAP,
    sanitize,
    style_header,
)

if TYPE_CHECKING:
    from openpyxl import Workbook
    from openpyxl.worksheet.worksheet import Worksheet

    from cmenlab.benchmarking.runner import BenchmarkResult

INFO_VALUE_WIDTH = 55  # applied by the assembler after its autowidth pass, which would otherwise overwrite it


def _format_stop(stop: object) -> str:
    """``{"max_fe": 5000}`` -> ``max_fe=5000``; an empty rule set means exact NFE."""
    if isinstance(stop, Mapping):
        if not stop:
            return "none (exact NFE = (epoch + 1) x pop_size)"
        return ", ".join(f"{key}={stop[key]}" for key in sorted(stop, key=str))
    return str(stop)


def write(wb: Workbook, result: BenchmarkResult, ref_algo: str) -> set[int]:
    ws = cast("Worksheet", wb.create_sheet(title="Benchmark Info"))
    ws.append(["Setting", "Value"])
    style_header(ws, 1, 2)

    cfg = result.config
    algorithms = list(cast("list[str]", cfg.get("algorithms", [])))
    info_data: list[tuple[str, object]] = [
        ("Date & Time", datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")),
        ("Suite", cfg.get("suite", "Custom")),
        ("Benchmark Kind", str(cfg.get("kind", "continuous"))),
        *(
            [("Dimension (ndim)", str(cfg["ndim"]))]
            if cfg.get("ndim") is not None
            else []
        ),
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

    return set()
