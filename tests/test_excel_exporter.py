import csv
import re
import zipfile
from pathlib import Path

import menzoo as mz
import numpy as np
import openpyxl
import pytest

from cmenlab.benchmarking.metrics import compute_problem_stats
from cmenlab.benchmarking.runner import BenchmarkResult, BenchmarkRunner
from cmenlab.problems.base import Problem
from cmenlab.problems.registry import load_problem_suite
from cmenlab.reporting.csv_exporter import export_benchmark_to_csv
from cmenlab.reporting.excel_exporter import export_benchmark_to_excel
from cmenlab.reporting.sheets.styles import Highlight

GWO = mz.get_optimizer("GreyWolfOptimizer")
GA = mz.get_optimizer("GA")
PSO = mz.get_optimizer("PSO")


def _assert_csv_exports(res: BenchmarkResult, csv_dir: Path) -> None:
    csv_paths = export_benchmark_to_csv(res, csv_dir)
    with csv_paths["detailed_metrics"].open(newline="", encoding="utf-8") as f:
        det_rows = list(csv.reader(f))
    for col in (
        "IQR",
        "Err_Best",
        "Success_Rate_pct",
        "AUC_Norm",
        "ECDF_AUC",
        "ERT",
        "X_Err_Mean",
        "Mean_CV",
        "Mean_NFE",
        "Final_Diversity",
    ):
        assert col in det_rows[0]
    with csv_paths["friedman_rankings"].open(newline="", encoding="utf-8") as f:
        rank_rows = list(csv.reader(f))
    assert any(r and r[0] == "Chi2_F" for r in rank_rows)
    with csv_paths["wilcoxon_analysis"].open(newline="", encoding="utf-8") as f:
        wil_rows = list(csv.reader(f))
    assert "p_Value_Holm" in wil_rows[0]
    assert "Outcome_Holm" in wil_rows[0]
    assert len(wil_rows) == 1 + len(res.stats) * 2
    assert csv_paths["trial_results"].exists()
    with csv_paths["trial_results"].open(newline="", encoding="utf-8") as f:
        trial_rows = list(csv.reader(f))
    assert trial_rows[0] == [
        "Problem",
        "Category",
        "Dim",
        "Algorithm",
        "Trial_Index",
        "Seed",
        "Fitness",
        "Runtime_s",
        "NFE",
        "Constraint_Violation",
        "Feasible",
    ]
    assert len(trial_rows) == 1 + len(res.stats) * 3 * 3
    assert [r[5] for r in trial_rows[1:4]] == ["42", "43", "44"]
    assert csv_paths["ecdf"].exists()
    with csv_paths["ecdf"].open(newline="", encoding="utf-8") as f:
        ecdf_rows = list(csv.reader(f))
    assert ecdf_rows[0] == ["Algorithm", "NFE", "ECDF"]
    assert len(ecdf_rows) > 1


def _assert_benchmark_info_sheet(wb: openpyxl.Workbook) -> None:
    ws_info = wb["Benchmark Info"]
    info_map = {row[0].value: row[1].value for row in ws_info.iter_rows()}
    for key in (
        "Suite",
        "Seed Base",
        "Error Tolerance (tol)",
        "Feasibility Tolerance (feas_tol)",
        "Git SHA",
        "Git Dirty",
        "cmenlab Version",
        "cmenpy Version",
        "menzoo Version",
        "numba Version",
        "opfunu-core Version",
        "enoppy-core Version",
        "numpy Version",
        "scipy Version",
        "Diversity Metric",
        "Constraint Handling",
        "Per-Trial Exports",
    ):
        assert key in info_map
    assert info_map["Suite"] == "quick"
    assert "Hussain et al." in str(info_map["Diversity Metric"])
    assert "amend_position" in str(info_map["Constraint Handling"])
    assert "Opfunu (analytical & CEC) + Enoppy (real-world engineering)" not in info_map.values()
    assert ws_info.column_dimensions["B"].width == 55


def _assert_summary_sheet(res: BenchmarkResult, wb: openpyxl.Workbook) -> None:
    ws = wb["Summary Comparison"]
    headers = [cell.value for cell in ws[4]]
    first = next(iter(res.stats))
    mean_col = headers.index("GWO Mean") + 1
    assert ws.cell(row=5, column=mean_col).value == pytest.approx(res.stats[first]["GWO"].mean)
    assert str(ws.cell(row=5, column=headers.index("GWO Rank") + 1).value).startswith("=IF(ISNUMBER(")
    assert ws.cell(row=5, column=headers.index("GA Sig Holm") + 1).value in (-1, 0, 1)
    assert "tblSummary" in ws.tables
    rules = [rule for block in ws.conditional_formatting for rule in block.rules]
    assert len(rules) == 1
    assert 'IF($D5="max"' in rules[0].formula[0]


@pytest.mark.parametrize(("highlight", "bold", "filled"), [("bold", True, False), ("fill", None, True)])
def test_excel_highlight_option(
    tmp_path: Path, highlight: Highlight, *, bold: bool | None, filled: bool
) -> None:
    res = BenchmarkRunner(algorithms={"GWO": GWO, "GA": GA}, epoch=5, pop_size=10, n_trials=2).run(
        load_problem_suite("quick", ndim=3)[:1], verbose=False
    )
    out = export_benchmark_to_excel(res, tmp_path / "h.xlsx", highlight=highlight)
    ws = openpyxl.load_workbook(out)["Summary Comparison"]
    style = next(iter(ws.conditional_formatting)).rules[0].dxf
    assert (style.font.b if style.font else None) is bold
    assert (style.fill is not None) is filled
    with pytest.raises(ValueError, match="highlight"):
        export_benchmark_to_excel(res, out, highlight="underline")  # ty: ignore[invalid-argument-type]


def test_excel_export_all_sheets(tmp_path: Path) -> None:
    probs = load_problem_suite("quick", ndim=3)[:2]
    runner = BenchmarkRunner(
        algorithms={"GWO": GWO, "GA": GA, "PSO": PSO},
        epoch=5,
        pop_size=10,
        n_trials=3,
    )
    res = runner.run(probs, verbose=False, suite="quick")
    assert res.friedman_test is not None

    out_file = tmp_path / "test_report.xlsx"
    exported_path = export_benchmark_to_excel(res, out_file)
    assert exported_path.exists()

    wb = openpyxl.load_workbook(exported_path)
    sheet_names = wb.sheetnames
    expected = [
        "Summary Comparison",
        "Statistical Rankings",
        "Wilcoxon Analysis",
        "Detailed Metrics",
        "Convergence Trajectories",
        "Benchmark Info",
    ]
    for exp in expected:
        assert exp in sheet_names

    ws_ranks = wb["Statistical Rankings"]
    rank_labels = [row[0].value for row in ws_ranks.iter_rows()]
    assert "Chi2_F" in rank_labels
    assert "Iman_Davenport_FF" in rank_labels

    ws_wilcox = wb["Wilcoxon Analysis"]
    headers = [cell.value for cell in ws_wilcox[1]]
    assert "U_Statistic" in headers
    assert "Effect_Size_r" in headers
    assert "Improvement_%" in headers
    assert "p_Value_Holm" in headers
    assert "Outcome_Holm" in headers

    ws_details = wb["Detailed Metrics"]
    det_headers = [cell.value for cell in ws_details[1]]
    for col in (
        "IQR",
        "Err_Best",
        "Success_Rate_%",
        "AUC_Norm",
        "ECDF_AUC",
        "NFE_to_Target",
        "ERT",
        "Pop_Std_Final",
        "X_Err_Mean",
        "Feas_Rate_%",
        "Mean_CV",
        "Mean_NFE",
        "Mean_Diversity",
        "Exploration_%",
        "Stagnation_Epochs",
    ):
        assert col in det_headers

    for algo_dict in res.stats.values():
        for st in algo_dict.values():
            assert st.mean_nfe > 0

    _assert_csv_exports(res, tmp_path / "csv")

    # Verify freeze_panes & auto_filter
    assert wb["Summary Comparison"].freeze_panes == "E5"
    assert wb["Statistical Rankings"].freeze_panes == "A5"
    assert wb["Wilcoxon Analysis"].freeze_panes == "C2"
    assert wb["Detailed Metrics"].freeze_panes == "E2"
    assert wb["Convergence Trajectories"].freeze_panes == "A2"
    assert "tblWilcoxon" in wb["Wilcoxon Analysis"].tables
    assert "tblDetails" in wb["Detailed Metrics"].tables
    assert "tblConvergence" in wb["Convergence Trajectories"].tables
    _assert_summary_sheet(res, wb)

    # Verify Summary Comparison W/T/L Raw & Holm rows
    sum_labels = [row[0].value for row in wb["Summary Comparison"].iter_rows()]
    assert any(isinstance(v, str) and "W/T/L (Raw)" in v for v in sum_labels)
    assert any(isinstance(v, str) and "W/T/L (Holm)" in v for v in sum_labels)

    # Verify Statistical Rankings per-category & post-hoc tables
    assert "Per-Category Friedman Rankings" in rank_labels
    assert any(isinstance(v, str) and "Friedman Post-Hoc" in v for v in rank_labels)

    # Verify Detailed Metrics new columns & number_format
    for col in ("f_global", "Friedman_Rank", "Wilcoxon_p_Holm", "Wilcoxon_sign_holm"):
        assert col in det_headers
    best_col_idx = det_headers.index("Best") + 1
    assert ws_details.cell(row=2, column=best_col_idx).number_format == "0.000E+00"

    # Verify Convergence Trajectories extended columns
    ws_conv = wb["Convergence Trajectories"]
    conv_headers = [cell.value for cell in ws_conv[1]]
    for col in ("NFE", "Mean_Diversity", "Exploration_%", "Exploitation_%"):
        assert col in conv_headers

    # Verify Benchmark Info metadata & col B width
    _assert_benchmark_info_sheet(wb)


def test_excel_no_nan_inf_xml_corruption(tmp_path: Path) -> None:
    st_na = compute_problem_stats(
        problem_name="UnknownProb",
        problem_category="Enoppy",
        ndim=2,
        algorithm_name="A1",
        trials_fitness=[5.0, 6.0],
        trials_time_s=[0.1, 0.1],
        trials_convergence=[[5.0, 5.0], [6.0, 6.0]],
        trials_nfe=[20, 20],
        f_global=None,
    )
    st_inf = compute_problem_stats(
        problem_name="FailProb",
        problem_category="Opfunu",
        ndim=2,
        algorithm_name="A1",
        trials_fitness=[5.0, 6.0],
        trials_time_s=[0.1, 0.1],
        trials_convergence=[[5.0, 5.0], [6.0, 6.0]],
        trials_nfe=[20, 20],
        f_global=0.0,
        trials_nfe_trajectories=[[10.0, 20.0], [10.0, 20.0]],
    )
    res = BenchmarkResult(
        stats={"UnknownProb": {"A1": st_na}, "FailProb": {"A1": st_inf}},
        wilcoxon_results={},
        friedman_ranks={"A1": 1.0},
        config={
            "algorithms": ["A1"],
            "ref_algo": "A1",
            "epoch": 2,
            "pop_size": 10,
            "n_trials": 2,
            "n_problems": 2,
        },
    )
    out = export_benchmark_to_excel(res, tmp_path / "nan_inf.xlsx")
    with zipfile.ZipFile(out, "r") as zf:
        for name in zf.namelist():
            if name.startswith("xl/worksheets/") and name.endswith(".xml"):
                xml_text = zf.read(name).decode("utf-8")
                xml_text = re.sub(r"</f>\s*<v\s*/>", "</f>", xml_text)  # formulas carry no cached value
                assert "<v />" not in xml_text
                assert "<v/>" not in xml_text
                assert ">nan<" not in xml_text.lower()
                assert ">inf<" not in xml_text.lower()


def _charts(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as zf:
        return [zf.read(n).decode() for n in zf.namelist() if re.fullmatch(r"xl/charts/chart\d+\.xml", n)]


def test_excel_charts_selection_and_format(tmp_path: Path) -> None:
    probs = load_problem_suite("quick", ndim=3)[:2]
    res = BenchmarkRunner(algorithms={"GWO": GWO, "GA": GA}, epoch=5, pop_size=10, n_trials=2).run(
        probs, verbose=False
    )

    every = export_benchmark_to_excel(res, tmp_path / "all.XLSX")
    xml = _charts(every)
    assert len(xml) == 1 + len(probs) * (2 + 2)  # ranking + (convergence, diversity, 2 x exploration)
    assert all('delete val="1"' not in chart for chart in xml)
    assert "Charts" in openpyxl.load_workbook(every).sheetnames

    only = export_benchmark_to_excel(res, tmp_path / "conv.xlsx", charts=("convergence",))
    assert len(_charts(only)) == len(probs)

    ecdf_only = export_benchmark_to_excel(res, tmp_path / "ecdf.xlsx", charts=("ecdf",))
    assert len(_charts(ecdf_only)) == 1

    none = export_benchmark_to_excel(res, tmp_path / "none.xlsx", charts=())
    assert _charts(none) == []
    assert "Charts" not in openpyxl.load_workbook(none).sheetnames

    with pytest.raises(ValueError, match="xlsx"):
        export_benchmark_to_excel(res, tmp_path / "old.xls")
    with pytest.raises(ValueError, match="charts"):
        export_benchmark_to_excel(res, tmp_path / "bad.xlsx", charts=("boxplot",))  # ty: ignore[invalid-argument-type]
    assert not (tmp_path / "old.xls").exists()
    assert not (tmp_path / "bad.xlsx").exists()


@pytest.mark.parametrize(("offset", "logarithmic"), [(1.0, True), (-1000.0, False)])
def test_convergence_chart_is_logarithmic_only_for_positive_fitness(
    tmp_path: Path, offset: float, *, logarithmic: bool
) -> None:
    problem = Problem(
        name=f"shifted{offset}",
        fn=lambda x: float(np.sum(np.asarray(x) ** 2)) + offset,
        low=[-5.0] * 3,
        up=[5.0] * 3,
    )
    res = BenchmarkRunner(algorithms={"GWO": GWO}, epoch=5, pop_size=10, n_trials=1).run(
        [problem], verbose=False
    )
    out = export_benchmark_to_excel(res, tmp_path / "log.xlsx", charts=("convergence",))
    assert ("logBase" in _charts(out)[0]) is logarithmic
