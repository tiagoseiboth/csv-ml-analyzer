"""Tests for unified CSV, JSON, and self-contained HTML report generation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from csv_ml_analyzer.analysis import (
    analyze_dataframe,
    compute_linear_regression,
    detect_outliers,
    summarize_categorical,
)
from csv_ml_analyzer.plotting import build_histogram_figure, figure_to_png_bytes
from csv_ml_analyzer.reporting import (
    ReportPayload,
    ReportPlotItem,
    build_report_html,
    export_dataframe_csv,
    export_report_html,
    export_report_json,
)


def test_export_csv_json_and_self_contained_html(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 20.0],
            "y": [2.0, 4.0, 6.0, 8.0, 10.0, 40.0],
            "cat": ["<A>", "B", "A", "B", "A", "A"],
        }
    )
    summary = analyze_dataframe(df, target="y")
    cats = summarize_categorical(df)
    outliers = detect_outliers(df)
    reg = compute_linear_regression(df, "x", "y")
    png_bytes = figure_to_png_bytes(build_histogram_figure(df, "x"))

    payload = ReportPayload(
        title="Relatorio Teste <CSV>",
        dataset_name="amostra.csv",
        n_rows=df.shape[0],
        n_columns=df.shape[1],
        summary=summary,
        categorical_stats=cats,
        outliers=outliers,
        regressions=[reg],
        plots=[ReportPlotItem(title="Histograma de x", png_bytes=png_bytes)],
    )

    csv_out = export_dataframe_csv(df, tmp_path / "table.csv")
    assert csv_out.exists()

    json_out = export_report_json(payload, tmp_path / "report.json")
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed["dataset_name"] == "amostra.csv"
    assert parsed["n_rows"] == 6

    html_str = build_report_html(payload)
    assert "Relatorio Teste &lt;CSV&gt;" in html_str
    assert "data:image/png;base64," in html_str
    assert "Histograma de x" in html_str

    html_out = export_report_html(payload, tmp_path / "report.html")
    assert html_out.exists()
    assert "<table" in html_out.read_text(encoding="utf-8")
