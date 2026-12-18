import json
from pathlib import Path

import h5py
import menzoo as mz
import numpy as np
import openpyxl
import pandas as pd
import pytest

import cmenlab as cml
from cmenlab.benchmarking.runner import BenchmarkRunner
from cmenlab.problems.base import Problem
from cmenlab.problems.registry import load_problem_suite
from cmenlab.reporting.csv_exporter import export_benchmark_to_csv
from cmenlab.reporting.excel_exporter import export_benchmark_to_excel
from cmenlab.reporting.hdf5_exporter import PopulationWriter, export_populations_to_hdf5

GWO = mz.get_optimizer("GreyWolfOptimizer")
PSO = mz.get_optimizer("PSO")


def test_export_populations_to_hdf5_and_manifest(tmp_path: Path) -> None:
    problems = load_problem_suite(suite_type="quick", ndim=5, selected_names=["Ackley01"])
    runner = BenchmarkRunner(
        algorithms={"GWO": GWO, "PSO": PSO},
        epoch=6,
        pop_size=10,
        n_trials=2,
        n_jobs=1,
        seed_base=42,
        save_populations=True,
        population_dtype="float32",
        population_stride=2,
    )
    res = runner.run(problems, verbose=False, suite="quick")
    assert "Opfunu_Ackley01_5D" in res.population_traces

    h5_1 = tmp_path / "run_1.h5"
    h5_2 = tmp_path / "run_2.h5"
    manifest = tmp_path / "manifest.jsonl"

    export_populations_to_hdf5(res, h5_1, run_id="run-001", manifest_path=manifest)
    export_populations_to_hdf5(res, h5_2, run_id="run-002", manifest_path=manifest)

    assert h5_1.exists()
    assert h5_2.exists()
    with h5py.File(h5_1, "r") as f:
        assert f.attrs["run_id"] == "run-001"
        assert f.attrs["suite"] == "quick"
        p_grp = f["Opfunu_Ackley01_5D"]
        assert int(p_grp.attrs["ndim"]) == 5

        t0 = p_grp["GWO"]["trial_000"]
        pos = t0["positions"][:]
        pop_sizes = t0["pop_sizes"][:]
        assert pos.dtype == np.float32
        assert pos.ndim == 3
        assert pos.shape[2] == 5
        assert len(pop_sizes) == pos.shape[0]
        assert int(t0.attrs["seed"]) == 42

        # every algorithm exports cleanly with valid pop_sizes
        pso_t0 = p_grp["PSO"]["trial_000"]
        assert pso_t0["positions"].shape[0] == len(pso_t0["pop_sizes"])

    lines = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert [r["run_id"] for r in lines] == ["run-001", "run-002"]


def test_streaming_populations_written_during_run(tmp_path: Path) -> None:
    prob = Problem(
        name="Sphere5",
        fn=lambda x: float(np.sum(np.asarray(x) ** 2)),
        low=[-5.0] * 5,
        up=[5.0] * 5,
        category="Test",
        f_global=0.0,
    )
    h5_path = tmp_path / "pops.h5"
    runner = BenchmarkRunner(
        algorithms={"GWO": GWO, "PSO": PSO},
        epoch=6,
        pop_size=10,
        n_trials=2,
        n_jobs=2,
        seed_base=42,
        populations_path=h5_path,
        population_stride=2,
    )
    assert runner.save_populations
    res = runner.run([prob], verbose=False, suite="stream")
    assert res.population_traces == {}

    with h5py.File(h5_path, "r") as f:
        assert f.attrs["suite"] == "stream"
        t0 = f["Sphere5"]["GWO"]["trial_000"]
        pos = t0["positions"][:]
        assert pos.ndim == 3
        assert pos.shape[1] == 10
        assert pos.shape[2] == 5
        assert pos.shape[0] == len(t0["pop_sizes"][:])
        assert int(t0.attrs["seed"]) == 42
        assert str(t0.attrs["stop_reason"]) in {"epoch", "fe"}
        assert f["Sphere5"]["PSO"]["trial_001"]["positions"].shape[2] == 5

    manifest = tmp_path / "manifest.jsonl"
    lines = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    assert lines[0]["h5_path"] == str(h5_path)
    assert lines[0]["stop"] == {"max_fe": 70}  # (epoch + 1) * pop_size


def _tiny_problem() -> Problem:
    return Problem(
        name="Sphere5",
        fn=lambda x: float(np.sum(np.asarray(x) ** 2)),
        low=[-5.0] * 5,
        up=[5.0] * 5,
        category="Test",
        f_global=0.0,
    )


def _tiny_trace() -> dict[str, object]:
    return {
        "positions": np.zeros((2, 3, 5), dtype=np.float32),
        "pop_sizes": np.array([3, 3], dtype=np.int32),
        "global_best_fit": [1.0, 0.5],
        "nfe_trajectory": [3, 6],
        "seed": 1,
        "best_fitness": 0.5,
        "runtime_s": 0.1,
        "nfe": 6,
        "stop_reason": "epoch",
    }


def test_writer_streams_to_partial_then_renames_on_close(tmp_path: Path) -> None:
    final = tmp_path / "pops.h5"
    partial = tmp_path / "pops.h5.partial"
    writer = PopulationWriter(final, {"suite": "t"}, manifest_path=tmp_path / "m.jsonl")
    writer.write_block(_tiny_problem(), "GWO", [_tiny_trace(), None])
    assert partial.exists()
    assert not final.exists()
    writer.close()
    assert final.exists()
    assert not partial.exists()
    with h5py.File(final, "r") as f:
        assert f["Sphere5"]["GWO"].keys() == {"trial_000"}


def test_writer_discard_deletes_partial_without_manifest(tmp_path: Path) -> None:
    final = tmp_path / "pops.h5"
    manifest = tmp_path / "m.jsonl"
    writer = PopulationWriter(final, {"suite": "t"}, manifest_path=manifest)
    writer.write_block(_tiny_problem(), "GWO", [_tiny_trace()])
    writer.discard()
    assert not final.exists()
    assert not (tmp_path / "pops.h5.partial").exists()
    assert not manifest.exists()


def test_context_manager_error_discards_partial_and_manifest(tmp_path: Path) -> None:
    final = tmp_path / "pops.h5"
    manifest = tmp_path / "m.jsonl"

    def _crash_inside_block() -> None:
        with PopulationWriter(final, {}, manifest_path=manifest) as w:
            w.write_block(_tiny_problem(), "GWO", [_tiny_trace()])
            raise RuntimeError("mid-run")

    with pytest.raises(RuntimeError, match="mid-run"):
        _crash_inside_block()
    assert not final.exists()
    assert not (tmp_path / "pops.h5.partial").exists()
    assert not manifest.exists()


def test_export_rejects_result_without_population_traces(tmp_path: Path) -> None:
    res = BenchmarkRunner(algorithms={"GWO": GWO}, epoch=5, pop_size=10, n_trials=1, n_jobs=1).run(
        [_tiny_problem()], verbose=False
    )
    out = tmp_path / "other.h5"
    with pytest.raises(ValueError, match="no population traces"):
        export_populations_to_hdf5(res, out)
    assert not out.exists()


def test_export_rejects_streamed_result(tmp_path: Path) -> None:
    """A streamed run keeps no traces in memory; exporting it must not write an empty file."""
    res = BenchmarkRunner(
        algorithms={"GWO": GWO},
        epoch=5,
        pop_size=10,
        n_trials=1,
        n_jobs=1,
        populations_path=tmp_path / "streamed.h5",
    ).run([_tiny_problem()], verbose=False)
    assert res.population_traces == {}
    out = tmp_path / "other.h5"
    with pytest.raises(ValueError, match="no population traces"):
        export_populations_to_hdf5(res, out)
    assert not out.exists()
    assert (tmp_path / "streamed.h5").exists()


@pytest.mark.parametrize("save_populations", [False, True])
def test_hdf5_round_trip_and_direct_exports(tmp_path: Path, *, save_populations: bool) -> None:
    prof = cml.profile(
        algorithms={"GWO": GWO, "PSO": PSO},
        problems=cml.search_problems("quick", ndim=3)[:1],
        name="H5RoundTrip",
    )
    h5_path = tmp_path / f"exp_{int(save_populations)}.h5"
    res = cml.create(
        prof,
        epoch=(4, 6),
        population=(10, 8),
        trials=2,
        seed=42,
        save_populations=save_populations,
    ).execute(njobs=1, path=h5_path)

    assert res.path == h5_path
    assert h5_path.exists()
    assert all(r.population_traces == {} for r in res)

    loaded = cml.load_benchmark_from_hdf5(h5_path, load_populations=save_populations)
    assert isinstance(loaded, cml.BenchmarkResults)
    assert len(loaded) == 2
    assert loaded.path == h5_path
    pd.testing.assert_frame_equal(loaded.to_dataframe(), res.to_dataframe(), check_dtype=False)
    for orig, back in zip(res, loaded, strict=True):
        assert back.friedman_ranks == orig.friedman_ranks
        assert back.config["epoch"] == orig.config["epoch"]
        assert back.config["pop_size"] == orig.config["pop_size"]
        if save_populations:
            prob = next(iter(orig.stats))
            assert len(back.population_traces[prob]["GWO"]) == 2
            assert np.asarray(back.population_traces[prob]["GWO"][0]["positions"]).ndim == 3
        else:
            assert back.population_traces == {}

    # Direct .h5 -> DataFrame, Excel, CSV
    pd.testing.assert_frame_equal(cml.to_dataframe(h5_path), res.to_dataframe(), check_dtype=False)
    xlsx_path = export_benchmark_to_excel(h5_path, tmp_path / f"out_{int(save_populations)}.xlsx")
    assert xlsx_path.exists()
    assert "Summary Comparison" in openpyxl.load_workbook(xlsx_path).sheetnames
    csv_paths = export_benchmark_to_csv(h5_path, tmp_path / f"csv_{int(save_populations)}")
    assert csv_paths["detailed_metrics"].exists()
    assert csv_paths["trial_results"].exists()


def test_load_benchmark_from_hdf5_rejects_wrong_format(tmp_path: Path) -> None:
    bad = tmp_path / "bad.h5"
    with h5py.File(bad, "w") as h5:
        h5.attrs["format_version"] = 1
    with pytest.raises(ValueError, match="format_version=2"):
        cml.load_benchmark_from_hdf5(bad)
