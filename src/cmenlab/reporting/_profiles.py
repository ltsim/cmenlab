"""Shared dispatch for exporters taking one ``BenchmarkResult`` or a sequence (one per profile)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, SupportsInt, cast

if TYPE_CHECKING:
    from pathlib import Path

    from cmenlab.benchmarking.runner import BenchmarkResult


def as_result_list(value: BenchmarkResult | Sequence[BenchmarkResult]) -> list[BenchmarkResult]:
    """Normalise a single result or a sequence of results to a list (a single result is never a Sequence)."""
    return list(value) if isinstance(value, Sequence) else [value]


def profile_label(result: BenchmarkResult) -> str:
    """``[D{ndim}_]E{epoch}xP{pop_size}`` from the scalar config values of one result."""
    epoch = int(cast("str | SupportsInt", result.config.get("epoch", 0)))
    pop_size = int(cast("str | SupportsInt", result.config.get("pop_size", 0)))
    raw_ndim = result.config.get("ndim")
    if raw_ndim is not None:
        ndim = int(cast("str | SupportsInt", raw_ndim))
        return f"D{ndim}_E{epoch}xP{pop_size}"
    return f"E{epoch}xP{pop_size}"


def labelled(results: list[BenchmarkResult]) -> list[tuple[str, BenchmarkResult]]:
    """Pair each result with its profile label; duplicate labels would overwrite each other, so reject."""
    pairs = [(profile_label(r), r) for r in results]
    labels = [label for label, _ in pairs]
    duplicates = sorted({lbl for lbl in labels if labels.count(lbl) > 1})
    if duplicates:
        raise ValueError(
            f"Duplicate profile labels {duplicates}: give each result a distinct ndim/epoch/pop_size"
        )
    return pairs


def suffixed(path: Path, label: str) -> Path:
    """``results.xlsx`` + ``E100xP500`` -> ``results_E100xP500.xlsx``."""
    return path.with_name(f"{path.stem}_{label}{path.suffix}")
