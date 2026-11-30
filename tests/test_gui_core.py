"""Headless Qt tests for DataFrameTableModel, SessionState, workers, and PDF export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt

from csv_ml_analyzer.gui.models import DataFrameTableModel
from csv_ml_analyzer.gui.pdf_export import export_html_to_pdf
from csv_ml_analyzer.gui.state import CsvLoadOptions, SessionState
from csv_ml_analyzer.reporting import ReportPayload, build_report_html


def test_dataframe_table_model_handles_values_headers_and_nans() -> None:
    df = pd.DataFrame({"nome": ["A", "B"], "valor": [12.34567, np.nan]})
    model = DataFrameTableModel(df)

    assert model.rowCount() == 2
    assert model.columnCount() == 2
    assert model.headerData(0, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole) == "nome"
    assert model.headerData(0, Qt.Orientation.Vertical, Qt.ItemDataRole.DisplayRole) == "1"
    assert model.data(model.index(0, 1), Qt.ItemDataRole.DisplayRole) == "12.3457"
    assert model.data(model.index(1, 1), Qt.ItemDataRole.DisplayRole) == ""


def test_session_state_resets_stale_results() -> None:
    state = SessionState()
    df1 = pd.DataFrame({"a": [1, 2, 3]})
    state.reset_for_new_dataset(df1, Path("um.csv"), CsvLoadOptions())
    state.regressions.append("dummy")  # type: ignore[arg-type]
    assert len(state.regressions) == 1

    df2 = pd.DataFrame({"b": [4, 5]})
    state.reset_for_new_dataset(df2, Path("dois.csv"), CsvLoadOptions(sep=";"))
    assert state.csv_path == Path("dois.csv")
    assert state.regressions == []
    assert state.training is None
    assert state.report_plots == []


def test_export_html_to_pdf_writes_valid_pdf_header(qapp: object, tmp_path: Path) -> None:
    html = build_report_html(ReportPayload(title="PDF Teste", dataset_name="teste.csv", n_rows=10, n_columns=2))
    pdf_path = export_html_to_pdf(html, tmp_path / "relatorio.pdf")

    assert pdf_path.exists()
    data = pdf_path.read_bytes()
    assert data[:5] == b"%PDF-"
    assert len(data) > 500
