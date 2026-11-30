"""Headless pytest-qt tests for DataTab, StatsTab, PlotsTab, and MlTab."""

from __future__ import annotations

import pandas as pd

from csv_ml_analyzer.analysis import generate_sample_dataset
from csv_ml_analyzer.gui.state import CsvLoadOptions, SessionState
from csv_ml_analyzer.gui.tabs.data_tab import DataTab
from csv_ml_analyzer.gui.tabs.ml_tab import MlTab
from csv_ml_analyzer.gui.tabs.plots_tab import PlotsTab
from csv_ml_analyzer.gui.tabs.stats_tab import StatsTab


def test_data_tab_displays_dataset_and_schema(qtbot: object, tmp_path: object) -> None:
    state = SessionState()
    tab = DataTab(state)
    qtbot.addWidget(tab)  # type: ignore[attr-defined]

    csv_file = generate_sample_dataset(tmp_path / "sample.csv", n_samples=40, seed=1)  # type: ignore[operator]
    df = pd.read_csv(csv_file)
    state.reset_for_new_dataset(df, csv_file, CsvLoadOptions())
    tab.on_dataset_loaded()

    assert tab.preview_model.rowCount() == 40
    assert tab.preview_model.columnCount() == 6
    assert tab.schema_model.rowCount() == 6


def test_stats_tab_runs_selected_analyses_synchronously(qtbot: object) -> None:
    state = SessionState()
    tab = StatsTab(state)
    qtbot.addWidget(tab)  # type: ignore[attr-defined]

    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "y": [2.0, 4.1, 5.9, 8.2, 10.0, 12.1, 13.8, 16.2],
            "grp": ["A", "A", "A", "A", "B", "B", "B", "B"],
            "grp2": ["S", "N", "S", "N", "N", "S", "N", "N"],
        }
    )
    state.df = df
    tab.on_dataset_loaded()

    tab.chk_descriptive.setChecked(True)
    tab.chk_categorical.setChecked(True)
    tab.chk_outliers.setChecked(True)
    tab.chk_corr_matrix.setChecked(True)
    tab.chk_regression.setChecked(True)
    tab.chk_hypothesis.setChecked(True)

    results = tab.compute_selected_analyses()
    tab.apply_analysis_results(results)

    assert state.summary is not None
    assert len(state.categorical_stats) == 2
    assert len(state.outliers) == 2
    assert state.correlation_matrix is not None
    assert len(state.regressions) == 1
    assert len(state.hypothesis_tests) == 1
    assert tab.result_tables["descritiva"].rowCount() == 2


def test_plots_tab_builds_and_adds_plot_to_report(qtbot: object) -> None:
    state = SessionState()
    tab = PlotsTab(state)
    qtbot.addWidget(tab)  # type: ignore[attr-defined]

    state.df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "y": [2.0, 4.0, 5.5, 8.2, 10.1, 12.0],
            "cat": ["A", "A", "B", "B", "C", "C"],
        }
    )
    tab.on_dataset_loaded()
    tab.combo_plot_type.setCurrentIndex(tab.combo_plot_type.findData("scatter"))
    tab.render_selected_plot()

    assert tab.current_figure is not None
    tab.add_current_to_report()
    assert len(state.report_plots) == 1


def test_ml_tab_trains_and_predicts_synchronously(qtbot: object) -> None:
    state = SessionState()
    tab = MlTab(state)
    qtbot.addWidget(tab)  # type: ignore[attr-defined]

    df = pd.DataFrame(
        {
            "f1": [float(i) for i in range(1, 31)],
            "f2": [float(i * 2) for i in range(1, 31)],
            "alvo": [float(i * 3 + 1) for i in range(1, 31)],
        }
    )
    state.df = df
    tab.on_dataset_loaded()
    tab.combo_target.setCurrentText("alvo")

    training = tab.train_model_sync()
    tab.apply_training_result(training)

    assert state.training is not None
    assert state.training.task_type == "regression"
    assert tab.cv_model.rowCount() == 3

    preds = tab.predict_on_dataframe(df[["f1", "f2"]].head(4))
    assert len(preds) == 4
    assert "prediction" in preds.columns
