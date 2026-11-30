"""Automated tests for CSV analysis, statistical plotting, ML training, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csv_ml_analyzer.analysis import analyze_dataframe, generate_sample_dataset, load_csv
from csv_ml_analyzer.cli import main
from csv_ml_analyzer.modeling import predict_dataframe, train_and_evaluate
from csv_ml_analyzer.plotting import generate_all_plots


def test_generate_load_and_analyze_csv(tmp_path: Path) -> None:
    csv_path = generate_sample_dataset(tmp_path / "housing.csv", n_samples=120, seed=7)
    df = load_csv(csv_path)

    assert df.shape == (120, 6)
    summary = analyze_dataframe(df, target="preco_brl")
    assert summary.n_rows == 120
    assert "area_m2" in summary.numeric_columns
    assert "bairro" in summary.categorical_columns
    assert summary.missing_by_column["area_m2"] > 0
    assert len(summary.target_correlations) == 4
    # area_m2 should be strongly positively correlated with preco_brl
    area_corr = next(c for c in summary.target_correlations if c.feature == "area_m2")
    assert area_corr.pearson_r > 0.7
    assert area_corr.pearson_pvalue < 0.001


def test_regression_pipeline_plots_and_predictions(tmp_path: Path) -> None:
    csv_path = generate_sample_dataset(tmp_path / "housing.csv", n_samples=220, seed=42)
    df = load_csv(csv_path)

    model_file = tmp_path / "model.joblib"
    training = train_and_evaluate(df, target="preco_brl", model_output_path=model_file)

    assert training.task_type == "regression"
    assert training.test_metrics["r2"] > 0.85
    assert training.test_metrics["rmse"] > 0.0
    assert len(training.cv_comparisons) == 3
    assert model_file.exists()

    plots = generate_all_plots(df, training, tmp_path / "plots")
    assert set(plots.keys()) == {"distributions", "correlation_heatmap", "model_diagnostics"}
    for plot_path in plots.values():
        assert plot_path.exists()
        assert plot_path.stat().st_size > 5_000
        # Verify PNG signature
        assert plot_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    unseen = pd.DataFrame(
        [
            {"area_m2": 120.0, "quartos": 3, "idade_anos": 5, "distancia_centro_km": 4.0, "bairro": "Jardins"},
            {"area_m2": np.nan, "quartos": 2, "idade_anos": 20, "distancia_centro_km": 12.0, "bairro": "Bairro Novo"},
        ]
    )
    preds = predict_dataframe(training.pipeline, unseen, training.feature_columns)
    assert "prediction" in preds.columns
    assert np.all(np.isfinite(preds["prediction"].to_numpy()))
    assert preds.loc[0, "prediction"] > preds.loc[1, "prediction"]


def test_classification_auto_detection(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n = 150
    x1 = rng.normal(0, 1, size=n)
    x2 = rng.normal(0, 1, size=n)
    region = rng.choice(["Norte", "Sul"], size=n)
    label = np.where(x1 + 0.8 * x2 + (region == "Norte") * 0.6 > 0.2, "aprovado", "reprovado")
    df = pd.DataFrame({"x1": x1, "x2": x2, "region": region, "status": label})

    training = train_and_evaluate(df, target="status")
    assert training.task_type == "classification"
    assert training.test_metrics["accuracy"] > 0.80

    plots = generate_all_plots(df, training, tmp_path / "cls_plots")
    assert plots["model_diagnostics"].exists()


def test_cli_end_to_end(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    out_dir = tmp_path / "outputs"
    exit_code = main(
        [
            "--generate-sample",
            "--csv",
            str(csv_path),
            "--target",
            "preco_brl",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert exit_code == 0
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["modeling"]["task_type"] == "regression"
    assert report["modeling"]["test_metrics"]["r2"] > 0.85
    assert (out_dir / "best_model.joblib").exists()
    assert (out_dir / "sample_predictions.csv").exists()


def test_missing_target_raises(tmp_path: Path) -> None:
    csv_path = generate_sample_dataset(tmp_path / "housing.csv", n_samples=30)
    df = load_csv(csv_path)
    with pytest.raises(KeyError):
        analyze_dataframe(df, target="coluna_inexistente")
