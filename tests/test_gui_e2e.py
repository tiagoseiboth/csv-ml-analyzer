"""End-to-end headless GUI workflow tests covering CSV load, stats, plots, ML, and HTML/PDF/JSON export."""

from __future__ import annotations

import json
from pathlib import Path

from csv_ml_analyzer.gui.app import main as gui_main
from csv_ml_analyzer.gui.main_window import MainWindow


def test_gui_smoke_test_cli_flag(qapp: object) -> None:
    assert gui_main(["--smoke-test"]) == 0


def test_gui_end_to_end_pipeline_and_exports(qtbot: object, tmp_path: Path) -> None:
    window = MainWindow()
    qtbot.addWidget(window)  # type: ignore[attr-defined]

    # 1. Load sample dataset synchronously via internal helper
    sample_csv = tmp_path / "sample_housing.csv"
    df = window._generate_and_load_sample(sample_csv)
    window._apply_loaded_dataset(df, sample_csv, window.data_tab.current_options())
    assert window.state.df is not None
    assert window.data_tab.preview_model.rowCount() == 300

    # 2. Run statistical analyses
    window.stats_tab.chk_regression.setChecked(True)
    res = window.stats_tab.compute_selected_analyses()
    window.stats_tab.apply_analysis_results(res)
    assert window.state.summary is not None

    # 3. Render plot and add to report
    window.plots_tab.render_selected_plot()
    window.plots_tab.add_current_to_report()
    assert len(window.state.report_plots) == 1

    # 4. Train ML model and open diagnostics
    window.ml_tab.combo_target.setCurrentText("preco_brl")
    training = window.ml_tab.train_model_sync()
    window.ml_tab.apply_training_result(training)
    window._open_ml_diagnostics()
    assert window.tabs.currentWidget() is window.plots_tab

    # 5. Export HTML, JSON, and PDF
    html_file = tmp_path / "out.html"
    json_file = tmp_path / "out.json"
    pdf_file = tmp_path / "out.pdf"
    window.export_report_to_path(html_file, "html")
    window.export_report_to_path(json_file, "json")
    window.export_report_to_path(pdf_file, "pdf")

    assert html_file.exists() and "data:image/png;base64," in html_file.read_text(encoding="utf-8")
    assert json.loads(json_file.read_text(encoding="utf-8"))["modeling"]["task_type"] == "regression"
    assert pdf_file.exists() and pdf_file.read_bytes()[:5] == b"%PDF-"
