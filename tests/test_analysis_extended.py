"""Extended unit tests for statistical analysis, CSV options, outliers, regression, and hypothesis tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csv_ml_analyzer.analysis import (
    analyze_dataframe,
    compute_correlation_matrix,
    compute_linear_regression,
    detect_outliers,
    load_csv,
    run_anova_test,
    run_chi_square_test,
    run_two_sample_test,
    summarize_categorical,
)


def test_load_csv_supports_custom_separator_decimal_and_encoding(tmp_path: Path) -> None:
    csv_path = tmp_path / "br_dados.csv"
    csv_path.write_text(
        " produto ; preco ; observacao \n"
        "Café;10,50;Ação\n"
        "Pão;25,75;Ótimo\n",
        encoding="latin-1",
    )

    df = load_csv(csv_path, sep=";", decimal=",", encoding="latin-1")
    assert list(df.columns) == ["produto", "preco", "observacao"]
    assert df["preco"].dtype.kind == "f"
    assert df.loc[0, "preco"] == pytest.approx(10.5)
    assert df.loc[1, "observacao"] == "Ótimo"


def test_load_csv_invalid_encoding_raises_descriptive_value_error(tmp_path: Path) -> None:
    csv_path = tmp_path / "latin1.csv"
    csv_path.write_bytes("nome,valor\nJosé,10\n".encode("latin-1"))

    with pytest.raises(ValueError, match="codificacao|separador"):
        load_csv(csv_path, encoding="utf-8")


def test_numeric_stats_include_dispersion_and_zero_mean_cv() -> None:
    df = pd.DataFrame(
        {
            "x": [10.0, 20.0, 30.0, 40.0, 50.0],
            "zero_mean": [-2.0, -1.0, 0.0, 1.0, 2.0],
            "const": [5.0, 5.0, 5.0, 5.0, 5.0],
        }
    )

    summary = analyze_dataframe(df)
    stats_map = {item.column: item for item in summary.numeric_stats}

    x_stat = stats_map["x"]
    assert x_stat.variance == pytest.approx(250.0)
    assert x_stat.data_range == pytest.approx(40.0)
    assert x_stat.iqr == pytest.approx(20.0)
    assert x_stat.cv == pytest.approx(np.std([10.0, 20.0, 30.0, 40.0, 50.0], ddof=1) / 30.0)

    assert stats_map["zero_mean"].cv is None
    assert stats_map["const"].variance == pytest.approx(0.0)
    assert stats_map["const"].data_range == pytest.approx(0.0)
    assert stats_map["const"].iqr == pytest.approx(0.0)
    assert stats_map["const"].cv == pytest.approx(0.0)


def test_summarize_categorical_columns() -> None:
    df = pd.DataFrame(
        {
            "bairro": ["Centro", "Centro", "Jardins", np.nan, "Vila Nova", "Centro"],
            "num": [1, 2, 3, 4, 5, 6],
        }
    )

    cats = summarize_categorical(df, top_n=2)
    assert len(cats) == 1
    cat = cats[0]
    assert cat.column == "bairro"
    assert cat.count == 5
    assert cat.missing == 1
    assert cat.unique == 3
    assert cat.mode == "Centro"
    assert cat.mode_freq == 3
    assert cat.mode_pct == pytest.approx(60.0)
    assert len(cat.top_values) == 2


def test_detect_outliers_iqr_and_zscore_with_constant_column() -> None:
    df = pd.DataFrame(
        {
            "valores": [10.0, 11.0, 12.0, 11.5, 10.5, 12.5, 11.2, 10.8, 12.1, 100.0],
            "constante": [7.0] * 10,
        }
    )

    iqr_res = {r.column: r for r in detect_outliers(df, method="iqr", iqr_factor=1.5)}
    assert iqr_res["valores"].outlier_count == 1
    assert iqr_res["valores"].outlier_pct == pytest.approx(10.0)
    assert iqr_res["constante"].outlier_count == 0

    z_res = {r.column: r for r in detect_outliers(df, method="zscore", z_threshold=2.5)}
    assert z_res["valores"].outlier_count == 1
    assert z_res["constante"].outlier_count == 0
    assert z_res["constante"].note is not None


@pytest.mark.parametrize("method", ["pearson", "spearman", "kendall"])
def test_compute_correlation_matrix_methods(method: str) -> None:
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "b": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            "c": [6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        }
    )

    result = compute_correlation_matrix(df, method=method)  # type: ignore[arg-type]
    assert result.method == method
    assert result.coefficients.loc["a", "b"] == pytest.approx(1.0)
    assert result.coefficients.loc["a", "c"] == pytest.approx(-1.0)
    assert result.pvalues.loc["a", "b"] < 0.01


def test_compute_linear_regression() -> None:
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0],
            "y": [5.0, 8.0, 11.0, 14.0, 17.0],  # y = 3x + 2
        }
    )

    reg = compute_linear_regression(df, "x", "y")
    assert reg.n == 5
    assert reg.slope == pytest.approx(3.0)
    assert reg.intercept == pytest.approx(2.0)
    assert reg.r_squared == pytest.approx(1.0)
    assert reg.p_value < 0.001
    assert "3.0000" in reg.equation


def test_two_sample_ttest_and_mannwhitney() -> None:
    df = pd.DataFrame(
        {
            "grupo": ["A"] * 8 + ["B"] * 8,
            "valor": [10, 11, 12, 10, 11, 13, 12, 11, 30, 31, 32, 29, 33, 30, 31, 32],
            "outra": [20, 21, 22, 20, 21, 23, 22, 21, 20, 21, 22, 20, 21, 23, 22, 21],
        }
    )

    t_res = run_two_sample_test(df, "valor", group_col="grupo", test="ttest_welch", alpha=0.05)
    assert t_res.significant is True
    assert t_res.p_value < 0.001

    mw_res = run_two_sample_test(df, "valor", group_col="grupo", test="mannwhitney", alpha=0.05)
    assert mw_res.significant is True
    assert mw_res.p_value < 0.01

    cols_res = run_two_sample_test(df, "valor", second_col="outra", test="ttest_welch", alpha=0.05)
    assert 0.0 <= cols_res.p_value <= 1.0


def test_anova_and_chi_square_and_validation_errors() -> None:
    df = pd.DataFrame(
        {
            "cat3": ["A"] * 5 + ["B"] * 5 + ["C"] * 5,
            "score": [10, 11, 12, 10, 11, 20, 21, 22, 20, 21, 30, 31, 32, 30, 31],
            "status": ["Sim"] * 5 + ["Sim", "Nao", "Sim", "Nao", "Nao"] + ["Nao"] * 5,
        }
    )

    anova_res = run_anova_test(df, "score", "cat3", alpha=0.05)
    assert anova_res.significant is True
    assert anova_res.p_value < 0.001

    chi_res = run_chi_square_test(df, "cat3", "status", alpha=0.05)
    assert chi_res.significant is True
    assert chi_res.p_value < 0.05

    with pytest.raises(ValueError, match="2 grupos"):
        run_two_sample_test(df, "score", group_col="cat3")
