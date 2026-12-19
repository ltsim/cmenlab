"""Shared dispatch for exporters taking one ``BenchmarkResult`` or a sequence (one per profile)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from cmenlab.reporting._meta import cfg_int

if TYPE_CHECKING:
    from cmenlab.benchmarking.runner import BenchmarkResult


def as_result_list(value: BenchmarkResult | Sequence[BenchmarkResult] | str | Path) -> list[BenchmarkResult]:
    """Normalise a single result, a sequence of results, or an HDF5 metrics file path to a list."""
    if isinstance(value, str | Path):
        from cmenlab.reporting.hdf5_exporter import load_benchmark_from_hdf5  # noqa: PLC0415

        return list(load_benchmark_from_hdf5(value))
    return list(value) if isinstance(value, Sequence) else [value]


def profile_label(result: BenchmarkResult) -> str:
    """``[D{ndim}_]E{epoch}xP{pop_size}`` from the scalar config values of one result."""
    epoch = cfg_int(result.config, "epoch")
    pop_size = cfg_int(result.config, "pop_size")
    if result.config.get("ndim") is not None:
        return f"D{cfg_int(result.config, 'ndim')}_E{epoch}xP{pop_size}"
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
