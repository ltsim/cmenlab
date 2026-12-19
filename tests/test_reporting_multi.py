"""Multi-profile export, custom metric columns and the stop row in Benchmark Info."""

import csv
import math
from pathlib import Path
from typing import Any

import h5py
import menzoo as mz
import openpyxl
import pytest

from cmenlab.benchmarking.metrics import compute_problem_stats
from cmenlab.benchmarking.runner import BenchmarkResult, BenchmarkRunner
from cmenlab.measures import metrics
from cmenlab.problems.registry import load_problem_suite
from cmenlab.reporting._profiles import profile_label
from cmenlab.reporting.csv_exporter import export_benchmark_to_csv
from cmenlab.reporting.excel_exporter import export_benchmark_report, export_benchmark_to_excel
from cmenlab.reporting.hdf5_exporter import export_populations_to_hdf5

GWO = mz.get_optimizer("GreyWolfOptimizer")
GA = mz.get_optimizer("GA")


@metrics
class _NoDefaults:
    defaults = False


def _run(epoch: int, pop_size: int, *, save_populations: bool = False) -> BenchmarkResult:
    runner = BenchmarkRunner(
        algorithms={"GWO": GWO, "GA": GA},
        epoch=epoch,
        pop_size=pop_size,
        n_trials=2,
        n_jobs=1,
        save_populations=save_populations,
    )
    problems = load_problem_suite("quick", ndim=3)[:1]
    return runner.run(problems, verbose=False, suite="quick")


@pytest.fixture(scope="module")
def profiles() -> list[BenchmarkResult]:
    return [_run(3, 8, save_populations=True), _run(4, 6, save_populations=True)]


def test_profile_label_uses_scalar_config(profiles: list[BenchmarkResult]) -> None:
    assert [profile_label(r) for r in profiles] == ["E3xP8", "E4xP6"]


def test_excel_sequence_writes_one_consolidated_workbook(
    tmp_path: Path, profiles: list[BenchmarkResult]
) -> None:
    path = export_benchmark_to_excel(profiles, tmp_path / "report.xlsx")
    assert path == (tmp_path / "report.xlsx").resolve()
    assert path.exists()
    wb = openpyxl.load_workbook(path)
    assert wb.sheetnames == [
        "Summary Comparison",
        "Statistical Rankings",
        "Wilcoxon Analysis",
        "Detailed Metrics",
        "Convergence Trajectories",
        "Benchmark Info",
    ]
    ws_sum = wb["Summary Comparison"]
    sum_headers = [c.value for c in ws_sum[4]]
    assert sum_headers[:2] == ["Profile", "Problem"]
    sum_profiles = [r[0] for r in ws_sum.iter_rows(min_row=5, values_only=True) if r[0] in {"E3xP8", "E4xP6"}]
    assert set(sum_profiles) == {"E3xP8", "E4xP6"}

    ws_det = wb["Detailed Metrics"]
    det_headers = [c.value for c in ws_det[1]]
    assert det_headers[:4] == ["Profile", "Dim", "Epoch", "Pop_Size"]
    det_rows = list(ws_det.iter_rows(min_row=2, values_only=True))
    assert {(r[0], r[2], r[3]) for r in det_rows} == {("E3xP8", 3, 8), ("E4xP6", 4, 6)}


def test_excel_single_element_sequence_matches_single_result(
    tmp_path: Path, profiles: list[BenchmarkResult]
) -> None:
    path = export_benchmark_to_excel([profiles[0]], tmp_path / "one.xlsx")
    assert path == (tmp_path / "one.xlsx").resolve()
    assert path.exists()
    assert "Charts" in openpyxl.load_workbook(path).sheetnames


def test_report_splits_summary_details_and_full_convergence(
    tmp_path: Path, profiles: list[BenchmarkResult]
) -> None:
    paths = export_benchmark_report(profiles[1], tmp_path / "rep")
    assert openpyxl.load_workbook(paths["summary"]).sheetnames == [
        "Summary Comparison",
        "Statistical Rankings",
        "Wilcoxon Analysis",
        "Benchmark Info",
        "Charts",
    ]
    assert openpyxl.load_workbook(paths["details"]).sheetnames == ["Detailed Metrics"]
    (problem,) = profiles[1].stats
    with (paths["convergence"] / f"{problem}.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {r["Algorithm"] for r in rows} == {"GWO", "GA"}
    assert len(rows) == sum(len(st.mean_convergence) for st in profiles[1].stats[problem].values())


def test_report_sequence_writes_consolidated_report(tmp_path: Path, profiles: list[BenchmarkResult]) -> None:
    paths = export_benchmark_report(profiles, tmp_path)
    resolved = tmp_path.resolve()
    assert paths == {
        "summary": resolved / "summary.xlsx",
        "details": resolved / "details.xlsx",
        "convergence": resolved / "convergence",
    }
    assert paths["summary"].exists()
    assert paths["details"].exists()
    assert openpyxl.load_workbook(paths["summary"]).sheetnames == [
        "Summary Comparison",
        "Statistical Rankings",
        "Wilcoxon Analysis",
        "Benchmark Info",
    ]
    ws_det = openpyxl.load_workbook(paths["details"])["Detailed Metrics"]
    assert [c.value for c in ws_det[1][:4]] == ["Profile", "Dim", "Epoch", "Pop_Size"]
    (problem,) = profiles[1].stats
    with (paths["convergence"] / f"{problem}.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0][:5] == ["Profile", "Dim", "Epoch", "Pop_Size", "Algorithm"]
    assert {tuple(r[:4]) for r in rows[1:]} == {("E3xP8", "3", "3", "8"), ("E4xP6", "3", "4", "6")}
    assert {r[4] for r in rows[1:]} == {"GWO", "GA"}


def test_csv_sequence_writes_consolidated_tables(tmp_path: Path, profiles: list[BenchmarkResult]) -> None:
    out = export_benchmark_to_csv(profiles, tmp_path / "csv")
    csv_dir = (tmp_path / "csv").resolve()
    assert out == {
        "detailed_metrics": csv_dir / "detailed_metrics.csv",
        "friedman_rankings": csv_dir / "friedman_rankings.csv",
        "wilcoxon_analysis": csv_dir / "wilcoxon_analysis.csv",
        "trial_results": csv_dir / "trial_results.csv",
        "ecdf": csv_dir / "ecdf.csv",
    }
    assert all(p.exists() for p in out.values())
    with out["detailed_metrics"].open(newline="", encoding="utf-8") as f:
        det_rows = list(csv.DictReader(f))
    assert list(det_rows[0])[:3] == ["Epoch", "Pop_Size", "Problem"]
    assert {(r["Epoch"], r["Pop_Size"]) for r in det_rows} == {("3", "8"), ("4", "6")}

    with out["trial_results"].open(newline="", encoding="utf-8") as f:
        trial_rows = list(csv.DictReader(f))
    assert list(trial_rows[0])[:3] == ["Epoch", "Pop_Size", "Problem"]
    assert {(r["Epoch"], r["Pop_Size"]) for r in trial_rows} == {("3", "8"), ("4", "6")}

    with out["ecdf"].open(newline="", encoding="utf-8") as f:
        ecdf_rows = list(csv.DictReader(f))
    assert list(ecdf_rows[0])[:3] == ["Dim", "Epoch", "Pop_Size"]
    assert {(r["Dim"], r["Epoch"], r["Pop_Size"]) for r in ecdf_rows} == {("3", "3", "8"), ("3", "4", "6")}


def test_hdf5_sequence_writes_consolidated_file(tmp_path: Path, profiles: list[BenchmarkResult]) -> None:
    out = export_populations_to_hdf5(profiles, tmp_path / "pops.h5", run_id="rid")
    assert out == tmp_path / "pops.h5"
    assert out.exists()
    (problem,) = profiles[1].stats
    with h5py.File(out, "r") as h5:
        assert h5.attrs["run_id"] == "rid"
        assert set(h5.keys()) == {"E3xP8", "E4xP6"}
        assert h5["E3xP8"].attrs["epoch"] == 3
        assert h5["E3xP8"].attrs["pop_size"] == 8
        assert h5["E4xP6"].attrs["epoch"] == 4
        assert h5["E4xP6"].attrs["pop_size"] == 6
        assert "trial_000" in h5["E4xP6"][problem]["GWO"]


def test_duplicate_profiles_are_rejected(tmp_path: Path, profiles: list[BenchmarkResult]) -> None:
    with pytest.raises(ValueError, match="Duplicate profile labels"):
        export_benchmark_to_excel([profiles[0], profiles[0]], tmp_path / "dup.xlsx")


def test_custom_metric_becomes_extra_column(tmp_path: Path) -> None:
    res = _run(3, 8)
    for algo_dict in res.stats.values():
        for st in algo_dict.values():
            st.values["my_metric"] = 1.5
            st.values["another"] = math.nan
    res.config["stop"] = {"max_fe": 500, "max_time": 10}

    xlsx = export_benchmark_to_excel(res, tmp_path / "extra.xlsx")
    wb = openpyxl.load_workbook(xlsx)
    header = [c.value for c in wb["Detailed Metrics"][1]]
    assert header[-2:] == ["another", "my_metric"]  # built-ins first, extras sorted by name
    assert header.index("Wilcoxon_sign_holm") < header.index("another")
    my_col = header.index("my_metric") + 1
    assert wb["Detailed Metrics"].cell(row=2, column=my_col).value == 1.5
    assert wb["Detailed Metrics"].cell(row=2, column=header.index("another") + 1).value is None

    info = {row[0].value: row[1].value for row in wb["Benchmark Info"].iter_rows()}
    assert info["Stop Criteria"] == "max_fe=500, max_time=10"
    assert "menzoo Version" in info
    assert "Diversity Metric" in info
    assert "Constraint Handling" in info
    assert info["Per-Trial Exports"] == "trial_results.csv, ecdf.csv, convergence/<problem>.csv"

    csv_paths = export_benchmark_to_csv(res, tmp_path / "csv")
    with csv_paths["detailed_metrics"].open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0][-2:] == ["another", "my_metric"]
    assert float(rows[1][-1]) == 1.5


def _first_cell(res: BenchmarkResult) -> tuple[str, str]:
    prob = next(iter(res.stats))
    return prob, next(iter(res.stats[prob]))


def _replace_cell(res: BenchmarkResult, prob: str, algo: str, **kwargs: Any) -> None:
    st = res.stats[prob][algo]
    res.stats[prob][algo] = compute_problem_stats(
        st.problem_name,
        st.problem_category,
        st.ndim,
        st.algorithm_name,
        st.trials_fitness,
        st.trials_time_s,
        trials_nfe=st.trials_nfe or None,
        **kwargs,
    )


def test_nan_cell_is_blank_in_csv_and_excel(tmp_path: Path) -> None:
    res = _run(3, 8)
    prob, algo = _first_cell(res)
    _replace_cell(res, prob, algo, metric_set=_NoDefaults())  # defaults=False: no fabricated zeros

    csv_paths = export_benchmark_to_csv(res, tmp_path / "csv")
    with csv_paths["detailed_metrics"].open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    row = next(r for r in rows[1:] if r[0] == prob and r[3] == algo)
    for col in ("Best", "Mean", "IQR", "Mean_Diversity", "Stagnation_Epochs", "Err_Mean"):
        assert row[header.index(col)] == "", col
    assert "nan" not in ",".join(row).lower()

    xlsx = export_benchmark_to_excel(res, tmp_path / "blank.xlsx")
    ws = openpyxl.load_workbook(xlsx)["Detailed Metrics"]
    xl_header = [c.value for c in ws[1]]
    xl_row = next(r for r in ws.iter_rows(min_row=2, values_only=True) if r[0] == prob and r[3] == algo)
    assert xl_row[xl_header.index("Best")] is None
    assert xl_row[xl_header.index("Mean_Diversity")] is None


def test_stop_reasons_column_only_when_recorded(tmp_path: Path) -> None:
    plain = _run(3, 8)
    for prob, algo_dict in plain.stats.items():  # drop the runner's stop reasons: the pre-existing layout
        for algo in algo_dict:
            _replace_cell(plain, prob, algo)
    csv_paths = export_benchmark_to_csv(plain, tmp_path / "plain")
    with csv_paths["detailed_metrics"].open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert "Stop_Reasons" not in header
    ws = openpyxl.load_workbook(export_benchmark_to_excel(plain, tmp_path / "plain.xlsx"))["Detailed Metrics"]
    assert "Stop_Reasons" not in [c.value for c in ws[1]]

    res = _run(3, 8)
    prob, algo = _first_cell(res)
    for p_name, algo_dict in res.stats.items():  # only the first cell records stop reasons
        for a_name in algo_dict:
            _replace_cell(res, p_name, a_name)
    _replace_cell(res, prob, algo, trials_stop_reason=["fe", "fe", "epoch"])
    csv_paths = export_benchmark_to_csv(res, tmp_path / "stops")
    with csv_paths["detailed_metrics"].open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    assert header.index("Stop_Reasons") == header.index("Stagnation_Epochs") + 1
    assert header.index("Stop_Reasons") < header.index("Friedman_Rank")
    row = next(r for r in rows[1:] if r[0] == prob and r[3] == algo)
    assert row[header.index("Stop_Reasons")] == "epoch:1;fe:2"
    other = next(r for r in rows[1:] if not (r[0] == prob and r[3] == algo))
    assert other[header.index("Stop_Reasons")] == ""

    ws = openpyxl.load_workbook(export_benchmark_to_excel(res, tmp_path / "stops.xlsx"))["Detailed Metrics"]
    xl_header = [c.value for c in ws[1]]
    xl_row = next(r for r in ws.iter_rows(min_row=2, values_only=True) if r[0] == prob and r[3] == algo)
    assert xl_row[xl_header.index("Stop_Reasons")] == "epoch:1;fe:2"


def test_csv_trials_carry_constraint_violation_per_trial(tmp_path: Path) -> None:
    runner = BenchmarkRunner(algorithms={"GWO": GWO}, epoch=5, pop_size=10, n_trials=2, n_jobs=1)
    problem = load_problem_suite("enoppy", ndim=0)[0]
    result = runner.run([problem], verbose=False, suite="enoppy")
    with export_benchmark_to_csv(result, tmp_path)["trial_results"].open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cv = result.stats[problem.name]["GWO"].trials_cv
    assert [float(r["Constraint_Violation"]) for r in rows] == pytest.approx(cv)
    assert [r["Feasible"] for r in rows] == [str(int(v <= 1e-6)) for v in cv]
