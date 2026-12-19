"""HDF5 persistence for benchmark results and per-iteration population trajectories.

Three entry points:

* ``export_benchmark_to_hdf5(result, path)`` persists complete benchmark results (format_version 2),
  optionally including population traces.
* ``load_benchmark_from_hdf5(path)`` reconstructs ``BenchmarkResults`` from a format_version 2 file.
* ``export_populations_to_hdf5(result, path)`` and ``PopulationWriter`` write population traces only.
  ``PopulationWriter`` is single-writer by design: only the process that owns the file may call it.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Self, SupportsFloat, SupportsInt, cast

import h5py
import numpy as np

from cmenlab.measures.base import ProblemAlgorithmStats
from cmenlab.measures.inference import FriedmanTestResult, WilcoxonComparison
from cmenlab.reporting._meta import cfg_int, git_sha
from cmenlab.reporting._profiles import as_result_list, labelled

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from types import TracebackType

    from cmenlab.benchmarking.runner import BenchmarkResult
    from cmenlab.declarative import BenchmarkResults
    from cmenlab.problems.base import Problem

FORMAT_VERSION = 2

_STATS_FLOAT_1D = (
    "trials_fitness",
    "trials_time_s",
    "trials_cv",
    "trials_init_best",
    "mean_convergence",
    "mean_nfe_trajectory",
    "diversity_trajectory",
    "exploration_trajectory",
    "exploitation_trajectory",
)
_STATS_INT_1D = ("trials_nfe",)
_STATS_RAGGED_2D = (
    ("trials_convergence", "trials_conv_lengths"),
    ("trials_nfe_trajectory", "trials_nfe_lengths"),
)
_STATS_NON_SCALARS = (
    frozenset({"problem_name", "algorithm_name", "values", "stop_reasons", "trials_epoch_series"})
    | frozenset(_STATS_FLOAT_1D)
    | frozenset(_STATS_INT_1D)
    | frozenset(name for name, _ in _STATS_RAGGED_2D)
)
_STATS_SCALARS = tuple(f.name for f in fields(ProblemAlgorithmStats) if f.name not in _STATS_NON_SCALARS)
_STATS_INT_SCALARS = frozenset({"ndim", "n_trials"})
_STATS_BOOL_SCALARS = frozenset({"maximize"})
_STATS_STR_SCALARS = frozenset({"problem_category"})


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
                prof_grp.attrs["epoch"] = cfg_int(res.config, "epoch")
                prof_grp.attrs["pop_size"] = cfg_int(res.config, "pop_size")
                if res.config.get("ndim") is not None:
                    prof_grp.attrs["ndim"] = cfg_int(res.config, "ndim")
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


def _run_meta(cfg: Mapping[str, object]) -> dict[str, object]:
    """Shared run config fields written to both HDF5 root attrs and manifest JSONL records."""
    return {
        "suite": str(cfg.get("suite", "Custom")),
        "epoch": cfg_int(cfg, "epoch"),
        "pop_size": cfg_int(cfg, "pop_size"),
        "n_trials": cfg_int(cfg, "n_trials"),
        "seed_base": cfg_int(cfg, "seed_base"),
        "stop": cfg.get("stop", {}),
        "algorithms": list(cast("list[str]", cfg.get("algorithms", []))),
    }


def _write_root_attrs(h5: h5py.File, cfg: Mapping[str, object], stamp: _RunStamp) -> None:
    meta = _run_meta(cfg)
    h5.attrs["run_id"] = stamp.run_id
    h5.attrs["created_at"] = stamp.created_at
    h5.attrs["git_sha"] = stamp.git_sha
    h5.attrs["suite"] = meta["suite"]
    h5.attrs["epoch"] = meta["epoch"]
    h5.attrs["pop_size"] = meta["pop_size"]
    h5.attrs["n_trials"] = meta["n_trials"]
    h5.attrs["seed_base"] = meta["seed_base"]
    h5.attrs["exact_nfe"] = bool(cfg.get("exact_nfe", True))
    h5.attrs["stop"] = json.dumps(meta["stop"], sort_keys=True)
    h5.attrs["algorithms"] = json.dumps(meta["algorithms"])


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


def export_benchmark_to_hdf5(  # noqa: PLR0913  # public exporter options
    result: BenchmarkResult | Sequence[BenchmarkResult],
    output_path: str | Path,
    *,
    include_populations: bool = False,
    run_id: str | None = None,
    manifest_path: str | Path | None = None,
    compression: str = "lzf",
) -> Path:
    """Persist complete benchmark result(s) to one HDF5 file (``format_version = 2``).

    Writes atomically via ``<output_path>.partial`` and renames on completion; deletes the partial file
    on error. Appends manifest JSONL record(s) only when ``manifest_path`` is explicitly provided.
    """
    results = as_result_list(result)
    if not results:
        raise ValueError("Cannot export an empty result sequence")
    pairs = labelled(results)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.partial")
    stamp = _new_stamp(run_id)
    cfg0 = results[0].config

    try:
        with h5py.File(tmp, "w", track_order=True) as h5:
            h5.attrs["format_version"] = FORMAT_VERSION
            h5.attrs["run_id"] = stamp.run_id
            h5.attrs["created_at"] = stamp.created_at
            h5.attrs["git_sha"] = stamp.git_sha
            h5.attrs["suite"] = str(cfg0.get("suite", "Custom"))
            h5.attrs["kind"] = str(cfg0.get("kind", ""))
            h5.attrs["mode"] = str(cfg0.get("mode", ""))
            h5.attrs["n_trials"] = cfg_int(cfg0, "n_trials")
            h5.attrs["seed_base"] = cfg_int(cfg0, "seed_base")
            h5.attrs["profile_labels"] = json.dumps([lbl for lbl, _ in pairs])

            for label, res in pairs:
                prof_grp = h5.create_group(label, track_order=True)
                _write_profile_attrs(prof_grp, res)
                probs_grp = prof_grp.create_group("problems", track_order=True)
                for prob_name, algo_dict in res.stats.items():
                    p_grp = probs_grp.create_group(prob_name, track_order=True)
                    if algo_dict:
                        first = next(iter(algo_dict.values()))
                        _write_problem_attrs(p_grp, first.problem_category, first.ndim, first.f_global)
                        p_grp.attrs["maximize"] = bool(first.maximize)
                    for algo_name, st in algo_dict.items():
                        a_grp = p_grp.create_group(algo_name)
                        _write_stats(a_grp, st, compression)
                        if (
                            include_populations
                            and prob_name in res.population_traces
                            and algo_name in res.population_traces[prob_name]
                        ):
                            _write_trials(
                                a_grp.create_group("populations"),
                                res.population_traces[prob_name][algo_name],
                                compression,
                            )
                h5.flush()
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    tmp.replace(out)
    if manifest_path is not None:
        manifest = Path(manifest_path)
        for res in results:
            ndims = sorted({_stats_problem_info(s)[1] for s in res.stats.values() if s})
            _append_manifest(manifest, res.config, stamp, out, problems=list(res.stats), ndims=ndims)
    return out


def load_benchmark_from_hdf5(path: str | Path, *, load_populations: bool = False) -> BenchmarkResults:
    """Reconstruct ``BenchmarkResults`` from a ``format_version = 2`` benchmark HDF5 file."""
    from cmenlab.benchmarking.runner import BenchmarkResult  # noqa: PLC0415  # circular import
    from cmenlab.declarative import BenchmarkResults  # noqa: PLC0415  # circular import

    h5_path = Path(path)
    results: list[BenchmarkResult] = []
    with h5py.File(h5_path, "r") as h5:
        raw_ver = h5.attrs.get("format_version")
        if raw_ver is None or int(cast("str | SupportsInt", raw_ver)) != FORMAT_VERSION:
            raise ValueError(
                f"{h5_path} is not a format_version={FORMAT_VERSION} benchmark metrics HDF5 file "
                f"(got format_version={raw_ver!r})"
            )
        labels = cast("list[str]", json.loads(str(h5.attrs["profile_labels"])))
        for label in labels:
            prof_grp = h5[label]
            if not isinstance(prof_grp, h5py.Group):
                raise TypeError(f"Profile entry {label!r} in {h5_path} is not an HDF5 group")
            config = cast("dict[str, object]", json.loads(str(prof_grp.attrs["config"])))
            friedman_ranks: dict[str, float] = {
                str(k): float(v) for k, v in json.loads(str(prof_grp.attrs["friedman_ranks"])).items()
            }
            raw_ft = str(prof_grp.attrs["friedman_test"])
            friedman_test = FriedmanTestResult(**json.loads(raw_ft)) if raw_ft else None
            raw_wilc = cast(
                "dict[str, dict[str, dict[str, Any]]]", json.loads(str(prof_grp.attrs["wilcoxon"]))
            )
            wilcoxon_results: dict[str, dict[str, WilcoxonComparison]] = {
                prob: {algo: WilcoxonComparison(**data) for algo, data in by_a.items()}
                for prob, by_a in raw_wilc.items()
            }
            stats: dict[str, dict[str, ProblemAlgorithmStats]] = {}
            pop_traces: dict[str, dict[str, list[dict[str, object]]]] = {}
            if "problems" in prof_grp and isinstance(prof_grp["problems"], h5py.Group):
                probs_grp = prof_grp["problems"]
                for prob_name in probs_grp:
                    p_grp = probs_grp[prob_name]
                    if not isinstance(p_grp, h5py.Group):
                        continue
                    stats[prob_name] = {}
                    for algo_name in p_grp:
                        a_grp = p_grp[algo_name]
                        if not isinstance(a_grp, h5py.Group):
                            continue
                        stats[prob_name][algo_name] = _read_stats(a_grp, prob_name, algo_name)
                        if (
                            load_populations
                            and "populations" in a_grp
                            and isinstance(a_grp["populations"], h5py.Group)
                        ):
                            pop_traces.setdefault(prob_name, {})[algo_name] = _read_trials(
                                a_grp["populations"]
                            )
            results.append(
                BenchmarkResult(
                    stats=stats,
                    wilcoxon_results=wilcoxon_results,
                    friedman_ranks=friedman_ranks,
                    config=config,
                    friedman_test=friedman_test,
                    population_traces=pop_traces,
                )
            )
    return BenchmarkResults(tuple(results), path=h5_path)


def _write_profile_attrs(prof_grp: h5py.Group, res: BenchmarkResult) -> None:
    cfg = res.config
    prof_grp.attrs["config"] = json.dumps(cfg, default=str)
    prof_grp.attrs["epoch"] = cfg_int(cfg, "epoch")
    prof_grp.attrs["pop_size"] = cfg_int(cfg, "pop_size")
    if cfg.get("ndim") is not None:
        prof_grp.attrs["ndim"] = cfg_int(cfg, "ndim")
    prof_grp.attrs["n_trials"] = cfg_int(cfg, "n_trials")
    prof_grp.attrs["seed_base"] = cfg_int(cfg, "seed_base")
    prof_grp.attrs["exact_nfe"] = bool(cfg.get("exact_nfe", True))
    prof_grp.attrs["suite"] = str(cfg.get("suite", "Custom"))
    prof_grp.attrs["ref_algo"] = str(cfg.get("ref_algo", ""))
    if cfg.get("tol") is not None:
        prof_grp.attrs["tol"] = float(cast("str | SupportsFloat", cfg["tol"]))
    if cfg.get("feas_tol") is not None:
        prof_grp.attrs["feas_tol"] = float(cast("str | SupportsFloat", cfg["feas_tol"]))
    prof_grp.attrs["friedman_ranks"] = json.dumps(res.friedman_ranks)
    prof_grp.attrs["friedman_test"] = (
        json.dumps(asdict(res.friedman_test)) if res.friedman_test is not None else ""
    )
    prof_grp.attrs["wilcoxon"] = json.dumps(
        {p: {a: asdict(w) for a, w in by_a.items()} for p, by_a in res.wilcoxon_results.items()}
    )


def _write_stats(a_grp: h5py.Group, st: ProblemAlgorithmStats, compression: str) -> None:
    for name in _STATS_SCALARS:
        a_grp.attrs[name] = getattr(st, name)
    a_grp.attrs["values"] = json.dumps(st.values)
    a_grp.attrs["stop_reasons"] = json.dumps(st.stop_reasons)
    a_grp.attrs["trials_epoch_series"] = json.dumps(st.trials_epoch_series)
    for name in _STATS_FLOAT_1D:
        arr = np.asarray(getattr(st, name), dtype=np.float64)
        a_grp.create_dataset(name, data=arr, compression=compression if arr.size > 0 else None)
    for name in _STATS_INT_1D:
        arr = np.asarray(getattr(st, name), dtype=np.int64)
        a_grp.create_dataset(name, data=arr, compression=compression if arr.size > 0 else None)
    for name, len_name in _STATS_RAGGED_2D:
        _write_ragged_2d(a_grp, name, len_name, getattr(st, name), compression)


def _read_stats(a_grp: h5py.Group, prob_name: str, algo_name: str) -> ProblemAlgorithmStats:
    kwargs: dict[str, object] = {"problem_name": prob_name, "algorithm_name": algo_name}
    for name in _STATS_SCALARS:
        raw = a_grp.attrs[name]
        if name in _STATS_INT_SCALARS:
            kwargs[name] = int(cast("str | SupportsInt", raw))
        elif name in _STATS_BOOL_SCALARS:
            kwargs[name] = bool(raw)
        elif name in _STATS_STR_SCALARS:
            kwargs[name] = str(raw)
        else:
            kwargs[name] = float(cast("str | SupportsFloat", raw))
    kwargs["values"] = json.loads(str(a_grp.attrs["values"]))
    kwargs["stop_reasons"] = json.loads(str(a_grp.attrs["stop_reasons"]))
    raw_es = a_grp.attrs.get("trials_epoch_series")
    kwargs["trials_epoch_series"] = json.loads(str(raw_es)) if raw_es is not None else []
    for name in _STATS_FLOAT_1D:
        kwargs[name] = np.asarray(a_grp[name], dtype=np.float64).tolist()
    for name in _STATS_INT_1D:
        kwargs[name] = np.asarray(a_grp[name], dtype=np.int64).tolist()
    for name, len_name in _STATS_RAGGED_2D:
        kwargs[name] = _read_ragged_2d(a_grp, name, len_name)
    return ProblemAlgorithmStats(**kwargs)  # ty: ignore[invalid-argument-type]


def _write_ragged_2d(
    grp: h5py.Group, name: str, len_name: str, rows: Sequence[Sequence[float]], compression: str
) -> None:
    if not rows:
        grp.create_dataset(name, data=np.empty((0, 0), dtype=np.float64))
        grp.create_dataset(len_name, data=np.empty(0, dtype=np.int32))
        return
    lengths = np.asarray([len(r) for r in rows], dtype=np.int32)
    max_len = max(len(r) for r in rows)
    arr = np.full((len(rows), max_len), np.nan, dtype=np.float64)
    for i, r in enumerate(rows):
        if r:
            arr[i, : len(r)] = r
    grp.create_dataset(name, data=arr, compression=compression if arr.size > 0 else None)
    grp.create_dataset(len_name, data=lengths)


def _read_ragged_2d(grp: h5py.Group, name: str, len_name: str) -> list[list[float]]:
    if name not in grp or len_name not in grp:
        return []
    arr = np.asarray(grp[name], dtype=np.float64)
    lengths = np.asarray(grp[len_name], dtype=np.int32)
    return [arr[i, : int(n)].tolist() for i, n in enumerate(lengths)]


def _read_trials(pop_grp: h5py.Group) -> list[dict[str, object]]:
    trials: list[dict[str, object]] = []
    for key in sorted(pop_grp):
        t_grp = pop_grp[key]
        if not isinstance(t_grp, h5py.Group):
            continue
        trials.append(
            {
                "seed": int(cast("str | SupportsInt", t_grp.attrs["seed"])),
                "best_fitness": float(cast("str | SupportsFloat", t_grp.attrs["best_fitness"])),
                "runtime_s": float(cast("str | SupportsFloat", t_grp.attrs["runtime_s"])),
                "nfe": int(cast("str | SupportsInt", t_grp.attrs["nfe"])),
                "stop_reason": str(t_grp.attrs["stop_reason"]),
                "positions": np.asarray(t_grp["positions"]),
                "pop_sizes": np.asarray(t_grp["pop_sizes"], dtype=np.int32),
                "global_best_fit": np.asarray(t_grp["global_best_fit"], dtype=np.float64),
                "nfe_trajectory": np.asarray(t_grp["nfe"], dtype=np.int64),
            }
        )
    return trials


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
        **_run_meta(cfg),
        "ndims": ndims,
        "problems": problems,
        "h5_path": str(out),
    }
    with manifest.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


__all__ = [
    "FORMAT_VERSION",
    "PopulationWriter",
    "export_benchmark_to_hdf5",
    "export_populations_to_hdf5",
    "load_benchmark_from_hdf5",
]
