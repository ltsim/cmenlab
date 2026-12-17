"""HDF5 exporter for per-iteration population trajectories across benchmark runs.

Two entry points share one layout:

* ``export_populations_to_hdf5(result, path)`` writes a finished ``BenchmarkResult``.
* ``PopulationWriter`` streams ``(problem, algorithm)`` blocks while a run is in progress.
  It is single-writer by design: only the process that owns the file may call it.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Self, SupportsFloat, SupportsInt, cast

import h5py
import numpy as np

from cmenlab.reporting._meta import git_sha
from cmenlab.reporting._profiles import as_result_list, labelled

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from types import TracebackType

    from cmenlab.benchmarking.metrics import ProblemAlgorithmStats
    from cmenlab.benchmarking.runner import BenchmarkResult
    from cmenlab.problems.base import Problem


class _RunStamp(NamedTuple):
    run_id: str
    created_at: str
    git_sha: str


def export_populations_to_hdf5(
    result: BenchmarkResult | Sequence[BenchmarkResult],
    output_path: str | Path,
    run_id: str | None = None,
    manifest_path: str | Path | None = None,
    compression: str = "lzf",
) -> Path:
    """Export population traces to one HDF5 file.

    A single result (or one-element sequence) writes ``/<problem>/<algorithm>/trial_<idx>/``.
    A multi-profile sequence writes ``/<profile_label>/<problem>/<algorithm>/trial_<idx>/`` with
    ``epoch``, ``pop_size`` and ``ndim`` (when set) stored as attributes on each profile group.

    Appends a JSONL summary record per profile to ``manifest_path`` (defaults to
    ``<output_path.parent>/manifest.jsonl``).
    """
    results = as_result_list(result)
    if not results:
        raise ValueError("Cannot export an empty result sequence")
    pairs = labelled(results)
    for res in results:
        if not res.population_traces:
            raise ValueError(
                "result has no population traces to export; run with save_populations=True, or with "
                "populations_path (traces are streamed to that file and dropped from the result)"
            )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    stamp = _new_stamp(run_id)

    with h5py.File(out, "w") as h5:
        _write_root_attrs(h5, results[0].config, stamp)
        if len(results) == 1:
            _write_result_problems(h5, results[0], compression)
        else:
            for label, res in pairs:
                prof_grp = h5.create_group(label)
                prof_grp.attrs["epoch"] = int(cast("str | SupportsInt", res.config.get("epoch", 0)))
                prof_grp.attrs["pop_size"] = int(cast("str | SupportsInt", res.config.get("pop_size", 0)))
                if (raw_ndim := res.config.get("ndim")) is not None:
                    prof_grp.attrs["ndim"] = int(cast("str | SupportsInt", raw_ndim))
                _write_result_problems(prof_grp, res, compression)

    manifest = Path(manifest_path) if manifest_path is not None else (out.parent / "manifest.jsonl")
    for res in results:
        ndims = sorted({_stats_problem_info(s)[1] for s in res.stats.values() if s})
        _append_manifest(
            manifest,
            res.config,
            stamp,
            out,
            problems=list(res.stats.keys()),
            ndims=ndims,
        )
    return out


def _write_result_problems(parent: h5py.Group, result: BenchmarkResult, compression: str) -> None:
    for prob_name, algo_traces in result.population_traces.items():
        prob_stats = result.stats.get(prob_name, {})
        p_grp = parent.create_group(prob_name)
        if prob_stats:
            _write_problem_attrs(p_grp, *_stats_problem_info(prob_stats))
        for algo_name, trials in algo_traces.items():
            _write_trials(p_grp.create_group(algo_name), trials, compression)


class PopulationWriter:
    """Incremental single-writer HDF5 sink: one ``(problem, algorithm)`` block per ``write_block`` call.

    Traces go to ``<name>.partial`` until ``close()``, which renames it to the final path and appends the
    manifest record; ``discard()`` deletes the partial file. A crashed run leaves only the ``.partial`` file.
    Use as a context manager, or call ``close()``.
    """

    def __init__(
        self,
        output_path: str | Path,
        config: Mapping[str, object],
        *,
        run_id: str | None = None,
        manifest_path: str | Path | None = None,
        compression: str = "lzf",
    ) -> None:
        self.path = Path(output_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._config = dict(config)
        self._stamp = _new_stamp(run_id)
        default_manifest = self.path.parent / "manifest.jsonl"
        self._manifest = Path(manifest_path) if manifest_path is not None else default_manifest
        self._compression = compression
        self._problems: list[str] = []
        self._ndims: set[int] = set()
        self._tmp = self.path.with_name(f"{self.path.name}.partial")
        self._h5: h5py.File | None = h5py.File(self._tmp, "w")
        _write_root_attrs(self._h5, self._config, self._stamp)

    def write_block(
        self,
        problem: Problem,
        algo_name: str,
        traces: Sequence[dict[str, object] | None],
    ) -> None:
        """Append one algorithm's trials on one problem; ``None`` entries are skipped."""
        h5 = self._open()
        if problem.name not in h5:
            p_grp = h5.create_group(problem.name)
            f_global = float(problem.f_global) if problem.f_global is not None else float("nan")
            _write_problem_attrs(p_grp, problem.category, int(problem.n_dims), f_global)
            self._problems.append(problem.name)
            self._ndims.add(int(problem.n_dims))
        p_grp = h5[problem.name]
        clean = [t for t in traces if t is not None]
        _write_trials(p_grp.create_group(algo_name), clean, self._compression)

    def close(self) -> Path:
        """Finalize the file under its final name and append its manifest record (idempotent)."""
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None
            self._tmp.replace(self.path)
            _append_manifest(
                self._manifest,
                self._config,
                self._stamp,
                self.path,
                problems=self._problems,
                ndims=sorted(self._ndims),
            )
        return self.path

    def discard(self) -> None:
        """Close and delete the partial file without a manifest record, e.g. after a failed run."""
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None
            self._tmp.unlink(missing_ok=True)

    def _open(self) -> h5py.File:
        if self._h5 is None:
            raise RuntimeError(f"PopulationWriter for {self.path} is already closed")
        return self._h5

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.close()
        else:
            self.discard()


def _new_stamp(run_id: str | None) -> _RunStamp:
    return _RunStamp(
        run_id=run_id or f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}",
        created_at=datetime.now(UTC).isoformat(),
        git_sha=git_sha(),
    )


def _stats_problem_info(prob_stats: Mapping[str, ProblemAlgorithmStats]) -> tuple[str, int, float]:
    """Return (category, ndim, f_global) of the first algorithm's stats for one problem."""
    first = next(iter(prob_stats.values()))
    return str(first.problem_category), int(first.ndim), float(first.f_global)


def _write_root_attrs(h5: h5py.File, cfg: Mapping[str, object], stamp: _RunStamp) -> None:
    h5.attrs["run_id"] = stamp.run_id
    h5.attrs["created_at"] = stamp.created_at
    h5.attrs["git_sha"] = stamp.git_sha
    h5.attrs["suite"] = str(cfg.get("suite", "Custom"))
    h5.attrs["epoch"] = int(cast("str | SupportsInt", cfg.get("epoch", 0)))
    h5.attrs["pop_size"] = int(cast("str | SupportsInt", cfg.get("pop_size", 0)))
    h5.attrs["n_trials"] = int(cast("str | SupportsInt", cfg.get("n_trials", 0)))
    h5.attrs["seed_base"] = int(cast("str | SupportsInt", cfg.get("seed_base", 0)))
    h5.attrs["exact_nfe"] = bool(cfg.get("exact_nfe", True))
    h5.attrs["stop"] = json.dumps(cfg.get("stop", {}), sort_keys=True)
    h5.attrs["algorithms"] = json.dumps(list(cast("list[str]", cfg.get("algorithms", []))))


def _write_problem_attrs(p_grp: h5py.Group, category: str, ndim: int, f_global: float) -> None:
    p_grp.attrs["category"] = category
    p_grp.attrs["ndim"] = ndim
    p_grp.attrs["f_global"] = f_global


def _write_trials(a_grp: h5py.Group, trials: list[dict[str, object]], compression: str) -> None:
    """Write the ``trial_<idx>`` groups of one algorithm; ``trials`` must hold no ``None`` entries."""
    for t_idx, trace in enumerate(trials):
        t_grp = a_grp.create_group(f"trial_{t_idx:03d}")
        t_grp.attrs["seed"] = int(cast("str | SupportsInt", trace.get("seed", -1)))
        t_grp.attrs["best_fitness"] = float(
            cast("str | SupportsFloat", trace.get("best_fitness", float("nan")))
        )
        t_grp.attrs["runtime_s"] = float(cast("str | SupportsFloat", trace.get("runtime_s", float("nan"))))
        t_grp.attrs["nfe"] = int(cast("str | SupportsInt", trace.get("nfe", 0)))
        t_grp.attrs["stop_reason"] = str(trace.get("stop_reason", ""))

        pos = np.asarray(trace["positions"])
        chunks = (1, pos.shape[1], pos.shape[2]) if pos.ndim == 3 and pos.shape[0] > 0 else None
        comp = compression if chunks is not None else None
        t_grp.create_dataset("positions", data=pos, chunks=chunks, compression=comp)
        t_grp.create_dataset("pop_sizes", data=np.asarray(trace["pop_sizes"], dtype=np.int32))
        t_grp.create_dataset(
            "global_best_fit",
            data=np.asarray(trace["global_best_fit"], dtype=np.float64),
        )
        t_grp.create_dataset("nfe", data=np.asarray(trace["nfe_trajectory"], dtype=np.int64))


def _append_manifest(  # noqa: PLR0913  # record fields are passed explicitly
    manifest: Path,
    cfg: Mapping[str, object],
    stamp: _RunStamp,
    out: Path,
    *,
    problems: list[str],
    ndims: list[int],
) -> None:
    """Append one JSONL summary record for this export to ``manifest``."""
    manifest.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "run_id": stamp.run_id,
        "timestamp": stamp.created_at,
        "git_sha": stamp.git_sha,
        "suite": str(cfg.get("suite", "Custom")),
        "epoch": int(cast("str | SupportsInt", cfg.get("epoch", 0))),
        "pop_size": int(cast("str | SupportsInt", cfg.get("pop_size", 0))),
        "n_trials": int(cast("str | SupportsInt", cfg.get("n_trials", 0))),
        "seed_base": int(cast("str | SupportsInt", cfg.get("seed_base", 0))),
        "stop": cfg.get("stop", {}),
        "ndims": ndims,
        "algorithms": list(cast("list[str]", cfg.get("algorithms", []))),
        "problems": problems,
        "h5_path": str(out),
    }
    with manifest.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


__all__ = ["PopulationWriter", "export_populations_to_hdf5"]
