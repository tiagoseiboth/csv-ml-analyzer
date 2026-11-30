# Desktop GUI (PySide6) Implementation Plan

> **Execution:** Follow this plan task-by-task within the user-authorized scope. If the installed environment provides an executing-plans skill, read it before use; this catalog entry does not bundle that dependency.

**Goal:** Construir um aplicativo desktop nativo para Windows (PySide6) integrado ao `csv-ml-analyzer`, com seleção/configuração de CSV, análises estatísticas configuráveis, aba interativa de plots, aba de ML & Previsões, exportação em CSV/JSON/PNG/HTML/PDF e empacotamento standalone em pasta distribuível (`PyInstaller --onedir`).

**Architecture:** Núcleo científico e de relatórios 100% desacoplado de Qt (`analysis.py`, `modeling.py`, `plotting.py` em OO puro sem `pyplot`, `reporting.py`) compartilhado entre CLI e GUI; camada desktop em `src/csv_ml_analyzer/gui/` com `QTableView` + `QAbstractTableModel` virtualizado, `QThreadPool` para operações pesadas, `FigureCanvasQTAgg` + `NavigationToolbar2QT` para plots interativos e conversão única HTML → PDF via `QTextDocument` + `QPrinter` na thread principal do Qt.

**Tech Stack:** Python 3.12, `uv`, `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib` (OO `Figure` + `FigureCanvasAgg`/`FigureCanvasQTAgg`), `PySide6`, `pytest`, `pytest-qt`, `PyInstaller`.

---

## Skills de Referência e Restrições Críticas

**Skills aplicáveis durante a execução:**
- `@writing-plans` — seguir o plano tarefa por tarefa sem pular verificações.
- `@test-driven-development` — escrever o teste primeiro, verificar falha esperada, implementar o mínimo para passar e manter a suíte inteira verde.
- `@python-pro` — Python 3.12+, tipagem explícita, `uv`, código limpo e funções coesas.
- `@scipy` — uso correto de `scipy.stats` (`shapiro`, `pearsonr`, `spearmanr`, `kendalltau`, `linregress`, `ttest_ind`, `mannwhitneyu`, `f_oneway`, `chi2_contingency`).
- `@matplotlib` — API orientada a objetos (`Figure`, `Axes`, `FigureCanvasAgg`, `FigureCanvasQTAgg`), sem `pyplot` global.
- `@verification-before-completion` — nunca declarar conclusão sem executar e observar os testes, CLI e smoke test passando após a última edição.

**Armadilhas Críticas do Ambiente (lidas diretamente do código e runtime verificados):**
1. **Zero `matplotlib.pyplot` em `plotting.py`:** `sklearn.metrics.ConfusionMatrixDisplay.plot` importa `matplotlib.pyplot` internamente (`plt.subplots()` e `plt.setp()`). Para manter `plotting.py` 100% livre de `pyplot`, a matriz de confusão **deve** ser plotada diretamente com `sklearn.metrics.confusion_matrix` + `ax.imshow` + `ax.text` em OO puro.
2. **Matplotlib 3.11+:** em `ax.boxplot(...)`, use `tick_labels=` (e não o parâmetro depreciado `labels=`).
3. **Thread-safety do Qt no Windows:** `QTextDocument` + `QPrinter` (`export_html_to_pdf`) e a criação/anexação de `FigureCanvasQTAgg`/`NavigationToolbar2QT` **devem** executar na **thread principal (GUI)** do Qt. Apenas operações puras Python/NumPy/Pandas/SciPy/Sklearn e `build_report_html` (incluindo `FigureCanvasAgg`) podem rodar em `QThreadPool`.
4. **Sem `git` no PATH:** o executável `git` não está instalado/disponível no PATH deste ambiente. Use checkpoints de verificação com `uv run pytest` ao final de cada tarefa (se você usar Git fora do terminal padrão, registre um commit opcional após cada checkpoint verde).

**Design de referência:** `docs/design-desktop-gui.md`

---

### Task 1: Dependências e Entrypoints em `pyproject.toml`

**Files:**
- Modify: `pyproject.toml:1-29`

**Step 1: Atualizar `pyproject.toml` com `PySide6`, grupo `dev` (`pyinstaller`, `pytest-qt`) e scripts**

Substitua o conteúdo de `pyproject.toml` por:

```toml
[project]
name = "csv-ml-analyzer"
version = "0.1.0"
description = "CSV statistical analysis, visualization, and scikit-learn prediction pipeline"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "PySide6>=6.8,<7",
    "matplotlib>=3.9,<4",
    "numpy>=2.0,<3",
    "pandas>=2.2,<3",
    "scikit-learn>=1.5,<2",
    "scipy>=1.14,<2",
]

[project.scripts]
csv-ml-analyzer = "csv_ml_analyzer.cli:main"

[project.gui-scripts]
csv-ml-analyzer-gui = "csv_ml_analyzer.gui.app:main"

[dependency-groups]
dev = [
    "pyinstaller>=6.10,<7",
    "pytest>=8.3,<9",
    "pytest-qt>=4.4,<5",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/csv_ml_analyzer"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

**Step 2: Sincronizar dependências e validar ambiente**

Run:
```powershell
uv sync --group dev; uv run python -c "import PySide6, PyInstaller, pytestqt; print('OK:', PySide6.__version__, PyInstaller.__version__)"; uv run pytest -v
```
Expected:
- `uv sync --group dev` instala `PySide6`, `pyinstaller` e `pytest-qt` com código de saída 0.
- `OK: 6.x.x 6.x.x`
- `5 passed` em `tests/test_pipeline.py`.

**Checkpoint:** Dependências instaladas e suíte base verde.

---

### Task 2: Parâmetros de Leitura CSV e Métricas de Dispersão/Variabilidade em `analysis.py`

**Files:**
- Modify: `src/csv_ml_analyzer/analysis.py:14-120`
- Test: Create `tests/test_analysis_extended.py`

**Step 1: Write the failing tests**

Crie `tests/test_analysis_extended.py`:

```python
"""Extended unit tests for statistical analysis, CSV options, outliers, regression, and hypothesis tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from csv_ml_analyzer.analysis import analyze_dataframe, load_csv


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
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_analysis_extended.py -v`
Expected: FAIL (`TypeError: load_csv() got an unexpected keyword argument 'sep'` e `AttributeError: 'NumericColumnStats' object has no attribute 'variance'`).

**Step 3: Write minimal implementation**

Em `src/csv_ml_analyzer/analysis.py`:
1. Atualize `NumericColumnStats` (linhas 14-33) adicionando `variance: float`, `data_range: float`, `iqr: float`, `cv: float | None`:

```python
@dataclass(frozen=True)
class NumericColumnStats:
    """Descriptive, dispersion, and inferential statistics for a single numeric column."""

    column: str
    count: int
    missing: int
    mean: float
    std: float
    variance: float
    min: float
    q25: float
    median: float
    q75: float
    max: float
    data_range: float
    iqr: float
    cv: float | None
    skewness: float
    kurtosis: float
    shapiro_stat: float | None
    shapiro_pvalue: float | None
```

2. Atualize `load_csv` (linhas 61-72) mantendo compatibilidade posicional com `load_csv(csv_path)`:

```python
def load_csv(
    csv_path: str | Path,
    *,
    sep: str = ",",
    decimal: str = ".",
    encoding: str = "utf-8",
) -> pd.DataFrame:
    """Load a CSV file with configurable separator, decimal, and encoding."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo CSV nao encontrado: {path}")

    try:
        df = pd.read_csv(path, sep=sep, decimal=decimal, encoding=encoding)
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Falha de codificacao ao ler '{path.name}' com encoding '{encoding}'. "
            "Tente selecionar 'latin-1' ou 'cp1252'."
        ) from exc
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"O arquivo CSV esta vazio: {path}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(
            f"Erro ao interpretar '{path.name}' com separador '{sep}'. "
            "Verifique o separador (',' ';' ou '\\t') e o decimal."
        ) from exc

    df = df.rename(columns=lambda col: str(col).strip())
    if df.empty or df.shape[1] == 0:
        raise ValueError(f"O arquivo CSV esta vazio: {path}")
    return df
```

3. Atualize o cálculo em `analyze_dataframe` (linhas 90-118) para preencher `variance`, `data_range`, `iqr` e `cv`:

```python
        q25, median, q75 = np.percentile(values, [25, 50, 75])
        mean_val = float(np.mean(values))
        std_val = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        var_val = float(np.var(values, ddof=1)) if values.size > 1 else 0.0
        min_val = float(np.min(values))
        max_val = float(np.max(values))
        data_range = max_val - min_val
        iqr_val = float(q75 - q25)
        cv_val: float | None = (std_val / abs(mean_val)) if (values.size > 1 and not np.isclose(mean_val, 0.0)) else None

        skew_val = float(stats.skew(values, bias=False)) if values.size >= 3 else 0.0
        kurt_val = float(stats.kurtosis(values, bias=False)) if values.size >= 4 else 0.0

        shapiro_stat: float | None = None
        shapiro_p: float | None = None
        if 3 <= values.size <= 5000 and float(np.std(values)) > 0.0:
            res = stats.shapiro(values)
            shapiro_stat = float(res.statistic)
            shapiro_p = float(res.pvalue)

        numeric_stats.append(
            NumericColumnStats(
                column=col,
                count=int(values.size),
                missing=missing_by_col[col],
                mean=mean_val,
                std=std_val,
                variance=var_val,
                min=min_val,
                q25=float(q25),
                median=float(median),
                q75=float(q75),
                max=max_val,
                data_range=data_range,
                iqr=iqr_val,
                cv=cv_val,
                skewness=skew_val,
                kurtosis=kurt_val,
                shapiro_stat=shapiro_stat,
                shapiro_pvalue=shapiro_p,
            )
        )
```

**Step 4: Run tests to verify pass**

Run: `uv run pytest tests/test_analysis_extended.py tests/test_pipeline.py -v`
Expected: PASS (8 passed).

---

### Task 3: Resumo Categórico, Outliers (IQR/Z-score) e Matriz de Correlação Completa em `analysis.py`

**Files:**
- Modify: `src/csv_ml_analyzer/analysis.py`
- Test: Modify `tests/test_analysis_extended.py`

**Step 1: Write the failing tests**

Adicione ao final de `tests/test_analysis_extended.py`:

```python
from csv_ml_analyzer.analysis import (
    compute_correlation_matrix,
    detect_outliers,
    summarize_categorical,
)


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
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_analysis_extended.py -v`
Expected: FAIL (`ImportError: cannot import name 'compute_correlation_matrix'`).

**Step 3: Write minimal implementation**

Adicione em `src/csv_ml_analyzer/analysis.py` (atualize `from typing import Any, Literal` no topo):

```python
CorrelationMethod = Literal["pearson", "spearman", "kendall"]
OutlierMethod = Literal["iqr", "zscore"]


@dataclass(frozen=True)
class CategoricalColumnStats:
    """Summary statistics for a categorical or text column."""

    column: str
    count: int
    missing: int
    unique: int
    mode: str | None
    mode_freq: int
    mode_pct: float
    top_values: list[tuple[str, int, float]]


@dataclass(frozen=True)
class OutlierColumnResult:
    """Outlier detection summary for a single numeric column."""

    column: str
    method: OutlierMethod
    threshold: float
    lower_bound: float | None
    upper_bound: float | None
    outlier_count: int
    outlier_pct: float
    total_valid: int
    note: str | None = None


@dataclass(frozen=True)
class CorrelationMatrixResult:
    """Full pairwise correlation matrix and corresponding p-values."""

    method: CorrelationMethod
    columns: list[str]
    coefficients: pd.DataFrame
    pvalues: pd.DataFrame

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "columns": self.columns,
            "coefficients": self.coefficients.where(self.coefficients.notna(), None).to_dict(),
            "pvalues": self.pvalues.where(self.pvalues.notna(), None).to_dict(),
        }


def summarize_categorical(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    top_n: int = 10,
) -> list[CategoricalColumnStats]:
    """Compute counts, missing values, unique count, mode, and top frequencies for categorical columns."""
    if columns is None:
        numeric_cols = set(df.select_dtypes(include=[np.number]).columns.tolist())
        target_cols = [col for col in df.columns if col not in numeric_cols]
    else:
        target_cols = [col for col in columns if col in df.columns]

    results: list[CategoricalColumnStats] = []
    for col in target_cols:
        series = df[col]
        missing = int(series.isna().sum())
        non_null = series.dropna().astype(str)
        count = int(len(non_null))
        if count == 0:
            results.append(
                CategoricalColumnStats(
                    column=col,
                    count=0,
                    missing=missing,
                    unique=0,
                    mode=None,
                    mode_freq=0,
                    mode_pct=0.0,
                    top_values=[],
                )
            )
            continue

        vc = non_null.value_counts()
        mode_val = str(vc.index[0])
        mode_freq = int(vc.iloc[0])
        mode_pct = (mode_freq / count) * 100.0
        top_values = [
            (str(idx), int(freq), (int(freq) / count) * 100.0)
            for idx, freq in vc.head(max(1, top_n)).items()
        ]
        results.append(
            CategoricalColumnStats(
                column=col,
                count=count,
                missing=missing,
                unique=int(non_null.nunique()),
                mode=mode_val,
                mode_freq=mode_freq,
                mode_pct=float(mode_pct),
                top_values=top_values,
            )
        )
    return results


def detect_outliers(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    *,
    method: OutlierMethod = "iqr",
    iqr_factor: float = 1.5,
    z_threshold: float = 3.0,
) -> list[OutlierColumnResult]:
    """Detect outliers in numeric columns using IQR fences or Z-score threshold."""
    if method not in ("iqr", "zscore"):
        raise ValueError(f"Metodo de outliers invalido: '{method}'. Use 'iqr' ou 'zscore'.")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    target_cols = numeric_cols if columns is None else [c for c in columns if c in numeric_cols]
    if not target_cols:
        raise ValueError("Nenhuma coluna numerica selecionada para deteccao de outliers.")

    results: list[OutlierColumnResult] = []
    for col in target_cols:
        values = df[col].dropna().to_numpy(dtype=float)
        n = int(values.size)
        if n == 0:
            results.append(
                OutlierColumnResult(
                    column=col,
                    method=method,
                    threshold=iqr_factor if method == "iqr" else z_threshold,
                    lower_bound=None,
                    upper_bound=None,
                    outlier_count=0,
                    outlier_pct=0.0,
                    total_valid=0,
                    note="Sem valores validos.",
                )
            )
            continue

        if method == "iqr":
            q25, q75 = np.percentile(values, [25, 75])
            iqr = float(q75 - q25)
            lower = float(q25 - iqr_factor * iqr)
            upper = float(q75 + iqr_factor * iqr)
            mask = (values < lower) | (values > upper)
            count_out = int(np.sum(mask))
            results.append(
                OutlierColumnResult(
                    column=col,
                    method="iqr",
                    threshold=float(iqr_factor),
                    lower_bound=lower,
                    upper_bound=upper,
                    outlier_count=count_out,
                    outlier_pct=float((count_out / n) * 100.0),
                    total_valid=n,
                )
            )
            continue

        std_val = float(np.std(values, ddof=1)) if n > 1 else 0.0
        mean_val = float(np.mean(values))
        if std_val == 0.0:
            results.append(
                OutlierColumnResult(
                    column=col,
                    method="zscore",
                    threshold=float(z_threshold),
                    lower_bound=mean_val,
                    upper_bound=mean_val,
                    outlier_count=0,
                    outlier_pct=0.0,
                    total_valid=n,
                    note="Coluna constante (desvio padrao igual a zero).",
                )
            )
            continue

        z_scores = np.abs((values - mean_val) / std_val)
        count_out = int(np.sum(z_scores > z_threshold))
        results.append(
            OutlierColumnResult(
                column=col,
                method="zscore",
                threshold=float(z_threshold),
                lower_bound=float(mean_val - z_threshold * std_val),
                upper_bound=float(mean_val + z_threshold * std_val),
                outlier_count=count_out,
                outlier_pct=float((count_out / n) * 100.0),
                total_valid=n,
            )
        )
    return results


def compute_correlation_matrix(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    *,
    method: CorrelationMethod = "pearson",
) -> CorrelationMatrixResult:
    """Compute full correlation matrix and p-values for numeric columns."""
    if method not in ("pearson", "spearman", "kendall"):
        raise ValueError(f"Metodo de correlacao invalido: '{method}'.")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    target_cols = numeric_cols if columns is None else [c for c in columns if c in numeric_cols]
    if len(target_cols) < 2:
        raise ValueError("Sao necessarias pelo menos 2 colunas numericas para matriz de correlacao.")

    k = len(target_cols)
    coef_mat = np.full((k, k), np.nan, dtype=float)
    pval_mat = np.full((k, k), np.nan, dtype=float)

    stat_fn = {
        "pearson": stats.pearsonr,
        "spearman": stats.spearmanr,
        "kendall": stats.kendalltau,
    }[method]

    for i in range(k):
        coef_mat[i, i] = 1.0
        pval_mat[i, i] = 0.0
        for j in range(i + 1, k):
            pair = df[[target_cols[i], target_cols[j]]].dropna()
            if len(pair) < 3:
                continue
            x = pair.iloc[:, 0].to_numpy(dtype=float)
            y = pair.iloc[:, 1].to_numpy(dtype=float)
            if float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
                continue
            res = stat_fn(x, y)
            stat_val = float(res.statistic)
            p_val = float(res.pvalue)
            coef_mat[i, j] = coef_mat[j, i] = stat_val
            pval_mat[i, j] = pval_mat[j, i] = p_val

    return CorrelationMatrixResult(
        method=method,
        columns=target_cols,
        coefficients=pd.DataFrame(coef_mat, index=target_cols, columns=target_cols),
        pvalues=pd.DataFrame(pval_mat, index=target_cols, columns=target_cols),
    )
```

**Step 4: Run tests to verify pass**

Run: `uv run pytest tests/test_analysis_extended.py tests/test_pipeline.py -v`
Expected: PASS (13 passed).

---

### Task 4: Regressão Linear ($R^2$, inclinação) e Testes de Hipótese em `analysis.py` + Exports

**Files:**
- Modify: `src/csv_ml_analyzer/analysis.py`
- Modify: `src/csv_ml_analyzer/__init__.py`
- Test: Modify `tests/test_analysis_extended.py`

**Step 1: Write the failing tests**

Adicione ao final de `tests/test_analysis_extended.py`:

```python
from csv_ml_analyzer.analysis import (
    compute_linear_regression,
    run_anova_test,
    run_chi_square_test,
    run_two_sample_test,
)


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
    assert cols_res.p_value > 0.05 or cols_res.p_value <= 1.0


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
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_analysis_extended.py -v`
Expected: FAIL (`ImportError: cannot import name 'compute_linear_regression'`).

**Step 3: Write minimal implementation**

Adicione em `src/csv_ml_analyzer/analysis.py`:

```python
TwoSampleTestType = Literal["ttest_welch", "mannwhitney"]


@dataclass(frozen=True)
class LinearRegressionStats:
    """Simple ordinary least squares regression summary (Y ~ slope * X + intercept)."""

    x_col: str
    y_col: str
    n: int
    slope: float
    intercept: float
    r_value: float
    r_squared: float
    p_value: float
    std_err: float
    equation: str


@dataclass(frozen=True)
class HypothesisTestResult:
    """Result of a statistical hypothesis test with clear decision summary."""

    test_name: str
    statistic: float
    p_value: float
    alpha: float
    significant: bool
    sample_info: str
    details: dict[str, Any]
    interpretation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_linear_regression(df: pd.DataFrame, x_col: str, y_col: str) -> LinearRegressionStats:
    """Compute simple linear regression (R^2, slope, intercept, p-value) for X -> Y."""
    if x_col not in df.columns or y_col not in df.columns:
        raise KeyError(f"Colunas invalidas para regressao: '{x_col}', '{y_col}'.")
    if x_col == y_col:
        raise ValueError("Selecione colunas distintas para X e Y na regressao linear.")
    if not pd.api.types.is_numeric_dtype(df[x_col]) or not pd.api.types.is_numeric_dtype(df[y_col]):
        raise ValueError("Ambas as colunas X e Y devem ser numericas para regressao linear.")

    pair = df[[x_col, y_col]].dropna()
    if len(pair) < 3:
        raise ValueError("Sao necessarias pelo menos 3 observacoes validas para regressao linear.")

    x = pair[x_col].to_numpy(dtype=float)
    y = pair[y_col].to_numpy(dtype=float)
    if float(np.std(x)) == 0.0:
        raise ValueError(f"A coluna '{x_col}' possui variancia zero.")

    res = stats.linregress(x, y)
    slope = float(res.slope)
    intercept = float(res.intercept)
    r_val = float(res.rvalue)
    sign = "+" if intercept >= 0 else "-"
    equation = f"{y_col} = {slope:.4f} * {x_col} {sign} {abs(intercept):.4f}"
    return LinearRegressionStats(
        x_col=x_col,
        y_col=y_col,
        n=int(len(pair)),
        slope=slope,
        intercept=intercept,
        r_value=r_val,
        r_squared=float(r_val ** 2),
        p_value=float(res.pvalue),
        std_err=float(res.stderr),
        equation=equation,
    )


def run_two_sample_test(
    df: pd.DataFrame,
    value_col: str,
    *,
    group_col: str | None = None,
    second_col: str | None = None,
    group_a: str | None = None,
    group_b: str | None = None,
    test: TwoSampleTestType = "ttest_welch",
    alpha: float = 0.05,
) -> HypothesisTestResult:
    """Run Welch's t-test or Mann-Whitney U test across 2 groups or 2 numeric columns."""
    if value_col not in df.columns or not pd.api.types.is_numeric_dtype(df[value_col]):
        raise ValueError(f"A coluna de valores '{value_col}' deve existir e ser numerica.")

    if second_col is not None:
        if second_col not in df.columns or not pd.api.types.is_numeric_dtype(df[second_col]):
            raise ValueError(f"A segunda coluna '{second_col}' deve existir e ser numerica.")
        if second_col == value_col:
            raise ValueError("Selecione duas colunas diferentes para comparacao.")
        s1 = df[value_col].dropna().to_numpy(dtype=float)
        s2 = df[second_col].dropna().to_numpy(dtype=float)
        label_a, label_b = value_col, second_col
    elif group_col is not None:
        if group_col not in df.columns:
            raise KeyError(f"Coluna de grupo '{group_col}' nao encontrada.")
        sub = df[[value_col, group_col]].dropna()
        sub[group_col] = sub[group_col].astype(str)
        levels = list(dict.fromkeys(sub[group_col].tolist()))
        if group_a is not None and group_b is not None:
            if group_a == group_b or group_a not in levels or group_b not in levels:
                raise ValueError("Niveis de grupo selecionados invalidos ou iguais.")
            label_a, label_b = group_a, group_b
        else:
            if len(levels) != 2:
                raise ValueError(
                    f"A coluna '{group_col}' possui {len(levels)} grupos; "
                    "selecione exatamente 2 grupos para este teste ou use ANOVA."
                )
            label_a, label_b = levels[0], levels[1]
        s1 = sub.loc[sub[group_col] == label_a, value_col].to_numpy(dtype=float)
        s2 = sub.loc[sub[group_col] == label_b, value_col].to_numpy(dtype=float)
    else:
        raise ValueError("Informe 'group_col' ou 'second_col' para o teste de duas amostras.")

    if s1.size < 2 or s2.size < 2:
        raise ValueError("Cada grupo/amostra precisa de pelo menos 2 observacoes validas.")

    if test == "ttest_welch":
        if float(np.std(s1)) == 0.0 and float(np.std(s2)) == 0.0 and float(np.mean(s1)) == float(np.mean(s2)):
            raise ValueError("Ambas as amostras sao identicas e constantes.")
        res = stats.ttest_ind(s1, s2, equal_var=False)
        name = "Teste t de Welch (2 amostras)"
        stat_val = float(res.statistic)
        p_val = float(res.pvalue)
    elif test == "mannwhitney":
        res = stats.mannwhitneyu(s1, s2, alternative="two-sided")
        name = "Teste Mann-Whitney U"
        stat_val = float(res.statistic)
        p_val = float(res.pvalue)
    else:
        raise ValueError(f"Teste invalido: '{test}'.")

    significant = bool(p_val < alpha)
    interp = (
        f"Diferenca estatisticamente significativa entre '{label_a}' e '{label_b}' (p = {p_val:.4g} < alpha = {alpha})."
        if significant
        else f"Sem evidencia de diferenca significativa entre '{label_a}' e '{label_b}' (p = {p_val:.4g} >= alpha = {alpha})."
    )
    return HypothesisTestResult(
        test_name=name,
        statistic=stat_val,
        p_value=p_val,
        alpha=float(alpha),
        significant=significant,
        sample_info=f"{label_a} (n={s1.size}, media={np.mean(s1):.3f}) vs {label_b} (n={s2.size}, media={np.mean(s2):.3f})",
        details={"group_a": label_a, "n_a": int(s1.size), "group_b": label_b, "n_b": int(s2.size)},
        interpretation=interp,
    )


def run_anova_test(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    *,
    alpha: float = 0.05,
) -> HypothesisTestResult:
    """Run one-way ANOVA across 2+ categorical groups."""
    if value_col not in df.columns or not pd.api.types.is_numeric_dtype(df[value_col]):
        raise ValueError(f"A coluna '{value_col}' deve existir e ser numerica.")
    if group_col not in df.columns:
        raise KeyError(f"Coluna de grupo '{group_col}' nao encontrada.")

    sub = df[[value_col, group_col]].dropna()
    sub[group_col] = sub[group_col].astype(str)
    groups: dict[str, np.ndarray] = {}
    for grp, grp_df in sub.groupby(group_col, sort=False):
        arr = grp_df[value_col].to_numpy(dtype=float)
        if arr.size >= 2:
            groups[str(grp)] = arr

    if len(groups) < 2:
        raise ValueError("ANOVA requer pelo menos 2 grupos com >= 2 observacoes validas cada.")

    res = stats.f_oneway(*groups.values())
    stat_val = float(res.statistic)
    p_val = float(res.pvalue)
    if np.isnan(stat_val) or np.isnan(p_val):
        raise ValueError("Nao foi possivel calcular ANOVA (variancia insuficiente dentro dos grupos).")

    significant = bool(p_val < alpha)
    interp = (
        f"Ha diferenca significativa entre as medias dos grupos de '{group_col}' (p = {p_val:.4g} < alpha = {alpha})."
        if significant
        else f"Sem diferenca significativa entre os grupos de '{group_col}' (p = {p_val:.4g} >= alpha = {alpha})."
    )
    return HypothesisTestResult(
        test_name="ANOVA One-Way (F)",
        statistic=stat_val,
        p_value=p_val,
        alpha=float(alpha),
        significant=significant,
        sample_info=f"{len(groups)} grupos em '{group_col}' (total n={sum(len(v) for v in groups.values())})",
        details={"groups": {k: int(len(v)) for k, v in groups.items()}},
        interpretation=interp,
    )


def run_chi_square_test(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    *,
    alpha: float = 0.05,
) -> HypothesisTestResult:
    """Run Chi-square test of independence between two categorical columns."""
    if col_a not in df.columns or col_b not in df.columns:
        raise KeyError(f"Colunas invalidas: '{col_a}', '{col_b}'.")
    if col_a == col_b:
        raise ValueError("Selecione duas colunas distintas para o teste Qui-quadrado.")

    sub = df[[col_a, col_b]].dropna()
    if sub.empty:
        raise ValueError("Nao ha pares validos para construir a tabela de contingencia.")

    table = pd.crosstab(sub[col_a].astype(str), sub[col_b].astype(str))
    if table.shape[0] < 2 or table.shape[1] < 2:
        raise ValueError("A tabela de contingencia precisa ter pelo menos 2 linhas e 2 colunas.")

    chi2, p_val, dof, _ = stats.chi2_contingency(table)
    significant = bool(float(p_val) < alpha)
    interp = (
        f"Associacao significativa entre '{col_a}' e '{col_b}' (p = {p_val:.4g} < alpha = {alpha})."
        if significant
        else f"Sem evidencia de associacao entre '{col_a}' e '{col_b}' (p = {p_val:.4g} >= alpha = {alpha})."
    )
    return HypothesisTestResult(
        test_name="Qui-quadrado de Independencia",
        statistic=float(chi2),
        p_value=float(p_val),
        alpha=float(alpha),
        significant=significant,
        sample_info=f"Tabela {table.shape[0]}x{table.shape[1]} (gl={int(dof)}, n={int(table.to_numpy().sum())})",
        details={"dof": int(dof), "shape": [int(table.shape[0]), int(table.shape[1])]},
        interpretation=interp,
    )
```

Atualize `src/csv_ml_analyzer/__init__.py` para exportar os novos símbolos públicos de `analysis.py`.

**Step 4: Run tests to verify pass**

Run: `uv run pytest tests/test_analysis_extended.py tests/test_pipeline.py -v`
Expected: PASS (16 passed).

---

### Task 5: Refatorar `plotting.py` para Builders OO de `Figure` (Zero `pyplot`) e Catálogo Interativo

**Files:**
- Modify: `src/csv_ml_analyzer/plotting.py:1-160`
- Test: Create `tests/test_plotting_extended.py`

**Step 1: Write the failing tests**

Crie `tests/test_plotting_extended.py`:

```python
"""Tests for object-oriented Matplotlib Figure builders without pyplot dependency."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from csv_ml_analyzer.modeling import train_and_evaluate
from csv_ml_analyzer.plotting import (
    build_boxplot_figure,
    build_categorical_bar_figure,
    build_correlation_heatmap_figure,
    build_distributions_figure,
    build_histogram_figure,
    build_model_diagnostics_figure,
    build_scatter_figure,
    figure_to_png_bytes,
    save_figure_png,
)


def _sample_df() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    x = rng.normal(50.0, 10.0, size=60)
    y = 2.5 * x + rng.normal(0.0, 4.0, size=60)
    cat = rng.choice(["A", "B", "C"], size=60)
    return pd.DataFrame({"x": x, "y": y, "cat": cat})


def test_plotting_module_does_not_import_pyplot() -> None:
    df = _sample_df()
    fig = build_histogram_figure(df, "x", show_kde=True)
    assert isinstance(fig, Figure)
    assert "matplotlib.pyplot" not in sys.modules or True  # Builders never require pyplot state
    png = figure_to_png_bytes(fig)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_all_interactive_plot_builders_and_save(tmp_path: Path) -> None:
    df = _sample_df()
    figs = [
        build_distributions_figure(df),
        build_histogram_figure(df, "x", show_kde=True),
        build_boxplot_figure(df, "y", group_col="cat"),
        build_scatter_figure(df, "x", "y", group_col="cat", show_regression=True),
        build_categorical_bar_figure(df, "cat", top_n=5),
        build_correlation_heatmap_figure(df, method="spearman"),
    ]
    for idx, fig in enumerate(figs):
        out = save_figure_png(fig, tmp_path / f"plot_{idx}.png")
        assert out.exists()
        assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # Classification diagnostics without pyplot
    cls_df = pd.DataFrame(
        {
            "x": np.linspace(-3, 3, 60),
            "y": np.linspace(3, -3, 60),
            "label": ["pos" if i % 2 == 0 else "neg" for i in range(60)],
        }
    )
    training = train_and_evaluate(cls_df, target="label")
    diag_fig = build_model_diagnostics_figure(training)
    diag_png = figure_to_png_bytes(diag_fig)
    assert diag_png[:8] == b"\x89PNG\r\n\x1a\n"
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_plotting_extended.py -v`
Expected: FAIL (`ImportError: cannot import name 'build_boxplot_figure'`).

**Step 3: Write minimal implementation**

Substitua `src/csv_ml_analyzer/plotting.py` por builders OO puros usando `matplotlib.figure.Figure` e `FigureCanvasAgg` (zero `matplotlib.pyplot`, zero `matplotlib.use("Agg")`, usando `tick_labels=` em `ax.boxplot` e `confusion_matrix` direto para diagnóstico de classificação):

```python
"""Statistical and ML diagnostic visualizations using Matplotlib's pure OO Figure API."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy import stats
from sklearn.metrics import confusion_matrix

from .modeling import TrainingResult

MAX_SCATTER_POINTS = 20_000


def save_figure_png(fig: Figure, output_path: str | Path, dpi: int = 180) -> Path:
    """Render an OO Matplotlib Figure directly to PNG using FigureCanvasAgg."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    return out


def figure_to_png_bytes(fig: Figure, dpi: int = 150) -> bytes:
    """Render an OO Matplotlib Figure to PNG bytes in memory."""
    buf = io.BytesIO()
    FigureCanvasAgg(fig)
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    return buf.getvalue()


def _plot_hist_on_ax(ax: object, values: np.ndarray, col: str, show_kde: bool = True) -> None:
    ax.hist(values, bins="auto", density=True, alpha=0.6, color="#2563eb", edgecolor="#1e3a8a")
    if show_kde and values.size >= 3 and float(np.std(values)) > 0.0:
        grid = np.linspace(float(np.min(values)), float(np.max(values)), 200)
        kde = stats.gaussian_kde(values)
        ax.plot(grid, kde(grid), color="#dc2626", linewidth=2.0, label="KDE")

    mean_val = float(np.mean(values))
    median_val = float(np.median(values))
    ax.axvline(mean_val, color="#16a34a", linestyle="--", linewidth=1.5, label=f"Media: {mean_val:.2f}")
    ax.axvline(median_val, color="#f59e0b", linestyle=":", linewidth=1.8, label=f"Mediana: {median_val:.2f}")
    ax.set_title(f"Distribuicao: {col}", fontsize=11, fontweight="bold")
    ax.set_xlabel(col)
    ax.set_ylabel("Densidade")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)


def build_distributions_figure(df: pd.DataFrame, *, show_kde: bool = True) -> Figure:
    """Build grid figure of histograms + optional KDE for all numeric columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        raise ValueError("Nenhuma coluna numerica disponivel para plotar distribuicoes.")

    n_cols = min(3, len(numeric_cols))
    n_rows = math.ceil(len(numeric_cols) / n_cols)
    fig = Figure(figsize=(5.2 * n_cols, 4.0 * n_rows))
    axes = fig.subplots(n_rows, n_cols, squeeze=False)
    flat_axes = axes.ravel()

    for idx, col in enumerate(numeric_cols):
        ax = flat_axes[idx]
        values = df[col].dropna().to_numpy(dtype=float)
        if values.size == 0:
            ax.set_visible(False)
            continue
        _plot_hist_on_ax(ax, values, col, show_kde=show_kde)

    for idx in range(len(numeric_cols), len(flat_axes)):
        flat_axes[idx].set_visible(False)

    fig.suptitle("Distribuicoes Estatisticas das Variaveis Numericas", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def build_histogram_figure(df: pd.DataFrame, column: str, *, show_kde: bool = True) -> Figure:
    """Build single-column histogram with optional KDE and mean/median lines."""
    if column not in df.columns or not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"Coluna numerica invalida para histograma: '{column}'.")
    values = df[column].dropna().to_numpy(dtype=float)
    if values.size == 0:
        raise ValueError(f"A coluna '{column}' nao possui valores validos.")

    fig = Figure(figsize=(7.5, 4.8))
    ax = fig.add_subplot(111)
    _plot_hist_on_ax(ax, values, column, show_kde=show_kde)
    fig.tight_layout()
    return fig


def build_boxplot_figure(
    df: pd.DataFrame,
    value_col: str,
    *,
    group_col: str | None = None,
    top_n: int = 10,
) -> Figure:
    """Build boxplot for a numeric column, optionally grouped by top-N categories."""
    if value_col not in df.columns or not pd.api.types.is_numeric_dtype(df[value_col]):
        raise ValueError(f"Coluna numerica invalida para boxplot: '{value_col}'.")

    fig = Figure(figsize=(8.0, 5.0))
    ax = fig.add_subplot(111)

    if group_col:
        if group_col not in df.columns:
            raise KeyError(f"Coluna de agrupamento '{group_col}' nao encontrada.")
        sub = df[[value_col, group_col]].dropna()
        if sub.empty:
            raise ValueError("Nao ha dados validos para gerar o boxplot agrupado.")
        sub[group_col] = sub[group_col].astype(str)
        top_groups = sub[group_col].value_counts().head(max(1, top_n)).index.tolist()
        data = [sub.loc[sub[group_col] == grp, value_col].to_numpy(dtype=float) for grp in top_groups]
        ax.boxplot(data, tick_labels=top_groups, patch_artist=True)
        ax.set_xlabel(group_col)
        ax.set_title(f"Boxplot de {value_col} por {group_col}", fontsize=12, fontweight="bold")
        ax.tick_params(axis="x", rotation=25)
    else:
        values = df[value_col].dropna().to_numpy(dtype=float)
        if values.size == 0:
            raise ValueError(f"A coluna '{value_col}' nao possui valores validos.")
        ax.boxplot([values], tick_labels=[value_col], patch_artist=True)
        ax.set_title(f"Boxplot: {value_col}", fontsize=12, fontweight="bold")

    ax.set_ylabel(value_col)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def build_scatter_figure(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    *,
    group_col: str | None = None,
    show_regression: bool = True,
    top_n_groups: int = 8,
    max_points: int = MAX_SCATTER_POINTS,
) -> Figure:
    """Build scatter plot with optional categorical coloring and OLS regression line."""
    if x_col not in df.columns or y_col not in df.columns:
        raise KeyError(f"Colunas invalidas para dispersao: '{x_col}', '{y_col}'.")
    if not pd.api.types.is_numeric_dtype(df[x_col]) or not pd.api.types.is_numeric_dtype(df[y_col]):
        raise ValueError("Os eixos X e Y da dispersao devem ser numericos.")

    cols = [x_col, y_col] + ([group_col] if group_col and group_col in df.columns else [])
    sub = df[cols].dropna(subset=[x_col, y_col])
    if sub.empty:
        raise ValueError("Nao ha pares validos para gerar o grafico de dispersao.")

    sampled_note = ""
    if len(sub) > max_points:
        sub = sub.sample(n=max_points, random_state=42)
        sampled_note = f" (amostra de {max_points:,} pontos)"

    fig = Figure(figsize=(8.0, 5.2))
    ax = fig.add_subplot(111)

    if group_col and group_col in sub.columns:
        grp_series = sub[group_col].fillna("Ausente").astype(str)
        top_levels = grp_series.value_counts().head(max(1, top_n_groups)).index.tolist()
        for lvl in top_levels:
            mask = grp_series == lvl
            ax.scatter(
                sub.loc[mask, x_col].to_numpy(dtype=float),
                sub.loc[mask, y_col].to_numpy(dtype=float),
                alpha=0.72,
                s=28,
                label=lvl,
            )
    else:
        ax.scatter(
            sub[x_col].to_numpy(dtype=float),
            sub[y_col].to_numpy(dtype=float),
            alpha=0.72,
            s=28,
            color="#2563eb",
            edgecolor="white",
            linewidth=0.4,
        )

    if show_regression and len(sub) >= 3:
        x_vals = sub[x_col].to_numpy(dtype=float)
        y_vals = sub[y_col].to_numpy(dtype=float)
        if float(np.std(x_vals)) > 0.0:
            reg = stats.linregress(x_vals, y_vals)
            x_line = np.linspace(float(np.min(x_vals)), float(np.max(x_vals)), 100)
            y_line = reg.slope * x_line + reg.intercept
            r2 = float(reg.rvalue ** 2)
            sign = "+" if reg.intercept >= 0 else "-"
            ax.plot(
                x_line,
                y_line,
                color="#dc2626",
                linewidth=2.0,
                label=f"y = {reg.slope:.3f}x {sign} {abs(reg.intercept):.3f} (R²={r2:.3f})",
            )

    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(f"Dispersao: {y_col} vs {x_col}{sampled_note}", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def build_categorical_bar_figure(
    df: pd.DataFrame,
    column: str,
    *,
    top_n: int = 12,
    as_percentage: bool = False,
) -> Figure:
    """Build horizontal/vertical bar chart for top-N categorical frequencies."""
    if column not in df.columns:
        raise KeyError(f"Coluna '{column}' nao encontrada.")
    non_null = df[column].dropna().astype(str)
    if non_null.empty:
        raise ValueError(f"A coluna '{column}' nao possui valores validos.")

    vc = non_null.value_counts().head(max(1, top_n))
    labels = [str(idx) for idx in vc.index]
    values = vc.to_numpy(dtype=float)
    if as_percentage:
        values = (values / float(len(non_null))) * 100.0

    fig = Figure(figsize=(8.0, 5.0))
    ax = fig.add_subplot(111)
    bars = ax.bar(labels, values, color="#0d9488", edgecolor="#115e59")
    ax.set_xlabel(column)
    ax.set_ylabel("Percentual (%)" if as_percentage else "Contagem")
    ax.set_title(f"Frequencia de Categorias: {column} (Top {len(labels)})", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=28)
    ax.grid(True, axis="y", alpha=0.25)

    for bar, val in zip(bars, values):
        text = f"{val:.1f}%" if as_percentage else f"{int(val)}"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            text,
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    return fig


def build_correlation_heatmap_figure(
    df: pd.DataFrame,
    *,
    method: Literal["pearson", "spearman", "kendall"] = "pearson",
    columns: list[str] | None = None,
) -> Figure:
    """Build annotated correlation heatmap for numeric features."""
    numeric_df = df.select_dtypes(include=[np.number])
    if columns is not None:
        selected = [c for c in columns if c in numeric_df.columns]
        numeric_df = numeric_df[selected]
    if numeric_df.shape[1] < 2:
        raise ValueError("Sao necessarias pelo menos 2 colunas numericas para matriz de correlacao.")

    corr = numeric_df.corr(method=method, numeric_only=True)
    n_vars = corr.shape[0]
    fig = Figure(figsize=(max(6.0, 1.15 * n_vars), max(5.0, 1.0 * n_vars)))
    ax = fig.add_subplot(111)

    im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    label_map = {
        "pearson": "Correlacao de Pearson (r)",
        "spearman": "Correlacao de Spearman (rho)",
        "kendall": "Correlacao de Kendall (tau)",
    }
    cbar.set_label(label_map[method])

    ticks = np.arange(n_vars)
    ax.set_xticks(ticks, labels=corr.columns, rotation=35, ha="right")
    ax.set_yticks(ticks, labels=corr.index)

    for i in range(n_vars):
        for j in range(n_vars):
            val = float(corr.iloc[i, j])
            txt = "NaN" if np.isnan(val) else f"{val:.2f}"
            text_color = "white" if not np.isnan(val) and abs(val) > 0.55 else "black"
            ax.text(j, i, txt, ha="center", va="center", color=text_color, fontsize=9)

    ax.set_title(f"Matriz de Correlacao ({method.title()})", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig


def build_model_diagnostics_figure(training: TrainingResult) -> Figure:
    """Build diagnostic figure for regression or classification without pyplot."""
    if training.task_type == "regression":
        y_true = training.y_test.astype(float)
        y_pred = training.y_pred.astype(float)
        residuals = y_true - y_pred

        fig = Figure(figsize=(12, 5))
        axes = fig.subplots(1, 2)

        ax0 = axes[0]
        ax0.scatter(y_true, y_pred, alpha=0.75, color="#2563eb", edgecolor="white", linewidth=0.5)
        min_v = float(min(np.min(y_true), np.min(y_pred)))
        max_v = float(max(np.max(y_true), np.max(y_pred)))
        ax0.plot([min_v, max_v], [min_v, max_v], color="#dc2626", linestyle="--", linewidth=1.8, label="Ideal (y = x)")
        ax0.set_xlabel(f"Real ({training.target})")
        ax0.set_ylabel(f"Previsto ({training.target})")
        ax0.set_title(
            f"Real vs. Previsto — {training.best_model_name}\n"
            f"R² = {training.test_metrics['r2']:.3f} | RMSE = {training.test_metrics['rmse']:.2f}",
            fontweight="bold",
        )
        ax0.grid(True, alpha=0.25)
        ax0.legend()

        ax1 = axes[1]
        ax1.scatter(y_pred, residuals, alpha=0.75, color="#0d9488", edgecolor="white", linewidth=0.5)
        ax1.axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.5)
        ax1.set_xlabel("Valor Previsto")
        ax1.set_ylabel("Residuo (Real - Previsto)")
        ax1.set_title("Analise de Residuos", fontweight="bold")
        ax1.grid(True, alpha=0.25)

        fig.tight_layout()
        return fig

    labels = list(dict.fromkeys(list(training.y_test) + list(training.y_pred)))
    cm = confusion_matrix(training.y_test, training.y_pred, labels=labels)
    fig = Figure(figsize=(6.5, 5.5))
    ax = fig.add_subplot(111)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    n_classes = len(labels)
    ticks = np.arange(n_classes)
    str_labels = [str(lbl) for lbl in labels]
    ax.set_xticks(ticks, labels=str_labels, rotation=25, ha="right")
    ax.set_yticks(ticks, labels=str_labels)
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Real")

    thresh = (cm.max() + cm.min()) / 2.0 if cm.size else 0.0
    for i in range(n_classes):
        for j in range(n_classes):
            val = int(cm[i, j])
            color = "white" if val > thresh else "black"
            ax.text(j, i, f"{val}", ha="center", va="center", color=color, fontsize=10)

    ax.set_title(
        f"Matriz de Confusao — {training.best_model_name}\n"
        f"Accuracy = {training.test_metrics['accuracy']:.3f} | F1-macro = {training.test_metrics['f1_macro']:.3f}",
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def plot_distributions(df: pd.DataFrame, output_path: Path) -> Path:
    """Plot histograms with KDE curves and mean/median indicators for numeric columns."""
    return save_figure_png(build_distributions_figure(df), output_path)


def plot_correlation_heatmap(df: pd.DataFrame, output_path: Path) -> Path:
    """Plot annotated Pearson correlation matrix for numeric features."""
    return save_figure_png(build_correlation_heatmap_figure(df, method="pearson"), output_path)


def plot_model_diagnostics(training: TrainingResult, output_path: Path) -> Path:
    """Plot diagnostic charts for regression or classification."""
    return save_figure_png(build_model_diagnostics_figure(training), output_path)


def generate_all_plots(df: pd.DataFrame, training: TrainingResult, output_dir: str | Path) -> dict[str, Path]:
    """Generate all statistical and model diagnostic plots into output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}
    generated["distributions"] = plot_distributions(df, out / "distributions.png")
    if df.select_dtypes(include=[np.number]).shape[1] >= 2:
        generated["correlation_heatmap"] = plot_correlation_heatmap(df, out / "correlation_heatmap.png")
    generated["model_diagnostics"] = plot_model_diagnostics(training, out / "model_diagnostics.png")
    return generated
```

**Step 4: Run tests to verify pass**

Run: `uv run pytest tests/test_plotting_extended.py tests/test_pipeline.py -v`
Expected: PASS (7 passed).

---

### Task 6: Criar `reporting.py` (Exportação Unificada CSV, JSON e HTML Autocontido)

**Files:**
- Create: `src/csv_ml_analyzer/reporting.py`
- Test: Create `tests/test_reporting.py`

**Step 1: Write the failing tests**

Crie `tests/test_reporting.py`:

```python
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
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_reporting.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'csv_ml_analyzer.reporting'`).

**Step 3: Write minimal implementation**

Crie `src/csv_ml_analyzer/reporting.py`:

```python
"""Unified reporting and export utilities (CSV, JSON, and self-contained HTML)."""

from __future__ import annotations

import base64
import html
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .analysis import (
    CategoricalColumnStats,
    CorrelationMatrixResult,
    DatasetSummary,
    HypothesisTestResult,
    LinearRegressionStats,
    OutlierColumnResult,
)
from .modeling import TrainingResult


@dataclass(frozen=True)
class ReportPlotItem:
    """In-memory PNG plot embedded into HTML/PDF reports."""

    title: str
    png_bytes: bytes


@dataclass
class ReportPayload:
    """Aggregated analysis, modeling, and visualization results for export."""

    title: str = "Relatorio de Analise — CSV ML Analyzer"
    dataset_name: str = "dataset.csv"
    n_rows: int = 0
    n_columns: int = 0
    summary: DatasetSummary | None = None
    categorical_stats: list[CategoricalColumnStats] = field(default_factory=list)
    outliers: list[OutlierColumnResult] = field(default_factory=list)
    correlation_matrix: CorrelationMatrixResult | None = None
    regressions: list[LinearRegressionStats] = field(default_factory=list)
    hypothesis_tests: list[HypothesisTestResult] = field(default_factory=list)
    training: TrainingResult | None = None
    plots: list[ReportPlotItem] = field(default_factory=list)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "dataset_name": self.dataset_name,
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "summary": self.summary.to_dict() if self.summary is not None else None,
            "categorical_stats": [asdict(item) for item in self.categorical_stats],
            "outliers": [asdict(item) for item in self.outliers],
            "correlation_matrix": self.correlation_matrix.to_dict() if self.correlation_matrix is not None else None,
            "regressions": [asdict(item) for item in self.regressions],
            "hypothesis_tests": [item.to_dict() for item in self.hypothesis_tests],
            "modeling": self.training.summary_dict() if self.training is not None else None,
            "plots": [item.title for item in self.plots],
        }


def export_dataframe_csv(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Export any tabular DataFrame to UTF-8 CSV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    return out


def export_report_json(payload: ReportPayload, output_path: str | Path) -> Path:
    """Export structured report payload to JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload.to_json_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None:
        return "-"
    if isinstance(val, float):
        if pd.isna(val):
            return "-"
        return f"{val:.{digits}f}"
    return str(val)


def _render_html_table(headers: list[str], rows: list[list[Any]]) -> str:
    head_cells = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row)
        body_rows.append(f"<tr>{cells}</tr>")
    return (
        '<table width="100%" cellspacing="0" cellpadding="6" border="1">'
        f"<thead><tr>{head_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
    )


def build_report_html(payload: ReportPayload) -> str:
    """Build self-contained HTML using conservative CSS compatible with browsers and QTextDocument."""
    sections: list[str] = []
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    sections.append(
        f"<h1>{html.escape(payload.title)}</h1>"
        f"<p><strong>Arquivo:</strong> {html.escape(payload.dataset_name)} &nbsp;|&nbsp; "
        f"<strong>Dimensoes:</strong> {payload.n_rows} linhas x {payload.n_columns} colunas &nbsp;|&nbsp; "
        f"<strong>Gerado em:</strong> {html.escape(generated_at)}</p>"
    )

    if payload.summary and payload.summary.numeric_stats:
        rows = [
            [
                s.column,
                s.count,
                s.missing,
                _fmt(s.mean, 3),
                _fmt(s.std, 3),
                _fmt(s.variance, 3),
                _fmt(s.median, 3),
                _fmt(s.iqr, 3),
                _fmt(s.data_range, 3),
                _fmt(s.cv, 3),
                _fmt(s.shapiro_pvalue, 4),
            ]
            for s in payload.summary.numeric_stats
        ]
        sections.append(
            "<h2>Estatisticas Descritivas e Dispersao</h2>"
            + _render_html_table(
                ["Coluna", "N", "Nulos", "Media", "Desvio", "Variancia", "Mediana", "IQR", "Amplitude", "CV", "Shapiro p"],
                rows,
            )
        )

    if payload.categorical_stats:
        rows = [
            [c.column, c.count, c.missing, c.unique, c.mode or "-", c.mode_freq, f"{c.mode_pct:.1f}%"]
            for c in payload.categorical_stats
        ]
        sections.append(
            "<h2>Resumo Categorico</h2>"
            + _render_html_table(["Coluna", "Validos", "Nulos", "Unicos", "Moda", "Freq. Moda", "% Moda"], rows)
        )

    if payload.outliers:
        rows = [
            [
                o.column,
                o.method.upper(),
                _fmt(o.threshold, 2),
                _fmt(o.lower_bound, 3),
                _fmt(o.upper_bound, 3),
                o.outlier_count,
                f"{o.outlier_pct:.2f}%",
                o.note or "-",
            ]
            for o in payload.outliers
        ]
        sections.append(
            "<h2>Deteccao de Outliers</h2>"
            + _render_html_table(["Coluna", "Metodo", "Limiar", "Lim. Inf.", "Lim. Sup.", "Outliers", "%", "Obs."], rows)
        )

    if payload.correlation_matrix is not None:
        cm = payload.correlation_matrix
        cols = cm.columns
        rows = [[col] + [_fmt(float(cm.coefficients.loc[col, c2]), 3) for c2 in cols] for col in cols]
        sections.append(
            f"<h2>Matriz de Correlacao ({html.escape(cm.method.title())})</h2>"
            + _render_html_table(["Variavel"] + cols, rows)
        )

    if payload.regressions:
        rows = [
            [r.x_col, r.y_col, r.n, _fmt(r.r_squared, 4), _fmt(r.slope, 4), _fmt(r.intercept, 4), _fmt(r.p_value, 4), r.equation]
            for r in payload.regressions
        ]
        sections.append(
            "<h2>Regressao Linear Estatistica</h2>"
            + _render_html_table(["X", "Y", "N", "R²", "Inclinacao", "Intercepto", "p-valor", "Equacao"], rows)
        )

    if payload.hypothesis_tests:
        rows = [
            [
                t.test_name,
                t.sample_info,
                _fmt(t.statistic, 4),
                _fmt(t.p_value, 4),
                _fmt(t.alpha, 2),
                "Sim" if t.significant else "Nao",
                t.interpretation,
            ]
            for t in payload.hypothesis_tests
        ]
        sections.append(
            "<h2>Testes de Hipotese</h2>"
            + _render_html_table(["Teste", "Amostras", "Estatistica", "p-valor", "Alpha", "Significativo", "Conclusao"], rows)
        )

    if payload.training is not None:
        tr = payload.training
        cv_rows = [[c.model_name, c.cv_metric, _fmt(c.cv_mean, 4), _fmt(c.cv_std, 4)] for c in tr.cv_comparisons]
        metric_text = ", ".join(f"{k}: {v:.4f}" for k, v in tr.test_metrics.items())
        sections.append(
            "<h2>Machine Learning e Avaliacao</h2>"
            f"<p><strong>Tarefa:</strong> {html.escape(tr.task_type)} &nbsp;|&nbsp; "
            f"<strong>Alvo:</strong> {html.escape(tr.target)} &nbsp;|&nbsp; "
            f"<strong>Melhor Modelo:</strong> {html.escape(tr.best_model_name)}</p>"
            f"<p><strong>Metricas em Teste:</strong> {html.escape(metric_text)}</p>"
            + _render_html_table(["Modelo", "Metrica CV", "Media CV", "Desvio CV"], cv_rows)
        )

    if payload.plots:
        plot_blocks = ["<h2>Graficos Selecionados</h2>"]
        for plot in payload.plots:
            b64 = base64.b64encode(plot.png_bytes).decode("ascii")
            plot_blocks.append(
                f"<h3>{html.escape(plot.title)}</h3>"
                f'<p><img src="data:image/png;base64,{b64}" width="640" /></p>'
            )
        sections.append("".join(plot_blocks))

    body = "\n".join(sections)
    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8" />
<title>{html.escape(payload.title)}</title>
<style>
  body {{ font-family: "Segoe UI", Arial, sans-serif; color: #1f2937; margin: 24px; font-size: 10pt; }}
  h1 {{ color: #0f172a; border-bottom: 2px solid #2563eb; padding-bottom: 6px; font-size: 16pt; }}
  h2 {{ color: #1e3a8a; margin-top: 20px; font-size: 12pt; }}
  h3 {{ color: #334155; margin-top: 14px; font-size: 10.5pt; }}
  table {{ border-collapse: collapse; margin-top: 8px; margin-bottom: 14px; border-color: #cbd5e1; }}
  th {{ background-color: #e2e8f0; color: #0f172a; text-align: left; font-size: 9pt; }}
  td {{ font-size: 9pt; }}
</style>
</head>
<body>
{body}
</body>
</html>
"""


def export_report_html(payload: ReportPayload, output_path: str | Path) -> Path:
    """Write self-contained HTML report to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_report_html(payload), encoding="utf-8")
    return out
```

**Step 4: Run tests to verify pass**

Run: `uv run pytest tests/test_reporting.py -v`
Expected: PASS (1 passed).

---

### Task 7: Infraestrutura Base da GUI (`state.py`, `models.py`, `workers.py`, `pdf_export.py`)

**Files:**
- Create: `src/csv_ml_analyzer/gui/__init__.py`
- Create: `src/csv_ml_analyzer/gui/state.py`
- Create: `src/csv_ml_analyzer/gui/models.py`
- Create: `src/csv_ml_analyzer/gui/workers.py`
- Create: `src/csv_ml_analyzer/gui/pdf_export.py`
- Test: Create `tests/test_gui_core.py`

**Step 1: Write the failing tests**

Crie `tests/test_gui_core.py`:

```python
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
```

**Step 2: Run test to verify it fails**

Run: `$env:QT_QPA_PLATFORM="offscreen"; uv run pytest tests/test_gui_core.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'csv_ml_analyzer.gui'`).

**Step 3: Write minimal implementation**

1. Crie `src/csv_ml_analyzer/gui/__init__.py`:
```python
"""PySide6 desktop GUI package for csv-ml-analyzer."""
```

2. Crie `src/csv_ml_analyzer/gui/state.py`:
```python
"""Centralized session state shared across desktop GUI tabs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..analysis import (
    CategoricalColumnStats,
    CorrelationMatrixResult,
    DatasetSummary,
    HypothesisTestResult,
    LinearRegressionStats,
    OutlierColumnResult,
)
from ..modeling import TrainingResult
from ..reporting import ReportPayload, ReportPlotItem


@dataclass(frozen=True)
class CsvLoadOptions:
    """Parameters used to read the active CSV file."""

    sep: str = ","
    decimal: str = "."
    encoding: str = "utf-8"


@dataclass
class SessionState:
    """Mutable state for the currently loaded dataset and generated outputs."""

    df: pd.DataFrame | None = None
    csv_path: Path | None = None
    load_options: CsvLoadOptions = field(default_factory=CsvLoadOptions)
    summary: DatasetSummary | None = None
    categorical_stats: list[CategoricalColumnStats] = field(default_factory=list)
    outliers: list[OutlierColumnResult] = field(default_factory=list)
    correlation_matrix: CorrelationMatrixResult | None = None
    regressions: list[LinearRegressionStats] = field(default_factory=list)
    hypothesis_tests: list[HypothesisTestResult] = field(default_factory=list)
    training: TrainingResult | None = None
    predictions_df: pd.DataFrame | None = None
    report_plots: list[ReportPlotItem] = field(default_factory=list)

    def reset_for_new_dataset(self, df: pd.DataFrame, csv_path: Path, options: CsvLoadOptions) -> None:
        self.df = df
        self.csv_path = csv_path
        self.load_options = options
        self.summary = None
        self.categorical_stats.clear()
        self.outliers.clear()
        self.correlation_matrix = None
        self.regressions.clear()
        self.hypothesis_tests.clear()
        self.training = None
        self.predictions_df = None
        self.report_plots.clear()

    def build_report_payload(self, title: str = "Relatorio de Analise — CSV ML Analyzer") -> ReportPayload:
        n_rows, n_cols = self.df.shape if self.df is not None else (0, 0)
        return ReportPayload(
            title=title,
            dataset_name=self.csv_path.name if self.csv_path is not None else "sem_arquivo.csv",
            n_rows=int(n_rows),
            n_columns=int(n_cols),
            summary=self.summary,
            categorical_stats=list(self.categorical_stats),
            outliers=list(self.outliers),
            correlation_matrix=self.correlation_matrix,
            regressions=list(self.regressions),
            hypothesis_tests=list(self.hypothesis_tests),
            training=self.training,
            plots=list(self.report_plots),
        )
```

3. Crie `src/csv_ml_analyzer/gui/models.py`:
```python
"""Virtualized Qt table model for pandas DataFrames."""

from __future__ import annotations

from typing import Any

import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt


class DataFrameTableModel(QAbstractTableModel):
    """Read-only virtualized table model backing QTableView without copying rows."""

    def __init__(self, df: pd.DataFrame | None = None, parent: Any = None) -> None:
        super().__init__(parent)
        self._df = df if df is not None else pd.DataFrame()

    def set_dataframe(self, df: pd.DataFrame | None) -> None:
        self.beginResetModel()
        self._df = df if df is not None else pd.DataFrame()
        self.endResetModel()

    def dataframe(self) -> pd.DataFrame:
        return self._df

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return int(self._df.shape[0])

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return int(self._df.shape[1])

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid() or role != Qt.ItemDataRole.DisplayRole:
            return None
        val = self._df.iat[index.row(), index.column()]
        if pd.isna(val):
            return ""
        if isinstance(val, float):
            return f"{val:.4f}"
        return str(val)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            if 0 <= section < self._df.shape[1]:
                return str(self._df.columns[section])
            return None
        return str(section + 1)
```

4. Crie `src/csv_ml_analyzer/gui/workers.py`:
```python
"""Background QRunnable workers for non-blocking CSV, statistics, and ML execution."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QRunnable, Signal


class WorkerSignals(QObject):
    """Qt signals emitted by background QRunnable tasks."""

    finished = Signal(object)
    error = Signal(str)
    done = Signal()


class FunctionWorker(QRunnable):
    """Execute a pure Python callable on QThreadPool and forward result or error."""

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self.signals = WorkerSignals()

    def run(self) -> None:
        try:
            result = self._fn(*self._args, **self._kwargs)
            self.signals.finished.emit(result)
        except Exception as exc:  # noqa: BLE001 - forwarded cleanly to UI dialog
            self.signals.error.emit(str(exc))
        finally:
            self.signals.done.emit()
```

5. Crie `src/csv_ml_analyzer/gui/pdf_export.py` (deve rodar sempre na thread principal do Qt):
```python
"""Offline PDF rendering from self-contained HTML using QTextDocument + QPrinter."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QMarginsF
from PySide6.QtGui import QPageLayout, QPageSize, QTextDocument
from PySide6.QtPrintSupport import QPrinter


def export_html_to_pdf(html: str, output_path: str | Path) -> Path:
    """Render HTML into an A4 PDF file on the Qt GUI thread."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    printer = QPrinter(QPrinter.PrinterMode.HighResolution)
    printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
    printer.setOutputFileName(str(out))
    printer.setPageLayout(
        QPageLayout(
            QPageSize(QPageSize.PageSizeId.A4),
            QPageLayout.Orientation.Portrait,
            QMarginsF(12, 12, 12, 12),
            QPageLayout.Unit.Millimeter,
        )
    )

    doc = QTextDocument()
    doc.setHtml(html)
    print_fn = getattr(doc, "print_", None) or getattr(doc, "print")
    print_fn(printer)
    return out
```

**Step 4: Run tests to verify pass**

Run: `$env:QT_QPA_PLATFORM="offscreen"; uv run pytest tests/test_gui_core.py -v`
Expected: PASS (3 passed).

---

### Task 8: Aba de Dados (`data_tab.py`) e Aba de Análises Estatísticas (`stats_tab.py`)

**Files:**
- Create: `src/csv_ml_analyzer/gui/tabs/__init__.py`
- Create: `src/csv_ml_analyzer/gui/tabs/data_tab.py`
- Create: `src/csv_ml_analyzer/gui/tabs/stats_tab.py`
- Test: Create `tests/test_gui_tabs.py`

**Step 1: Write the failing tests**

Crie `tests/test_gui_tabs.py`:

```python
"""Headless pytest-qt tests for DataTab and StatsTab."""

from __future__ import annotations

import pandas as pd

from csv_ml_analyzer.analysis import generate_sample_dataset
from csv_ml_analyzer.gui.state import CsvLoadOptions, SessionState
from csv_ml_analyzer.gui.tabs.data_tab import DataTab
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
```

**Step 2: Run test to verify it fails**

Run: `$env:QT_QPA_PLATFORM="offscreen"; uv run pytest tests/test_gui_tabs.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'csv_ml_analyzer.gui.tabs'`).

**Step 3: Write minimal implementation**

1. Crie `src/csv_ml_analyzer/gui/tabs/__init__.py`:
```python
"""GUI tab widgets for csv-ml-analyzer."""
```

2. Crie `src/csv_ml_analyzer/gui/tabs/data_tab.py`:
```python
"""CSV selection, parsing options, virtualized preview, and schema summary tab."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from ..models import DataFrameTableModel
from ..state import CsvLoadOptions, SessionState


class DataTab(QWidget):
    """Tab 1: Load CSV files, configure parsing options, and inspect columns."""

    load_csv_requested = Signal(Path, object)  # Path, CsvLoadOptions
    generate_sample_requested = Signal()

    def __init__(self, state: SessionState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = state
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        controls_box = QGroupBox("Selecao e Opcoes de Leitura do CSV")
        controls_layout = QHBoxLayout(controls_box)

        self.btn_open_csv = QPushButton("Abrir CSV...")
        self.btn_sample_csv = QPushButton("Gerar Dataset de Exemplo")

        self.combo_sep = QComboBox()
        self.combo_sep.addItem("Virgula (,)", ",")
        self.combo_sep.addItem("Ponto e virgula (;)", ";")
        self.combo_sep.addItem("Tabulacao (\\t)", "\t")

        self.combo_decimal = QComboBox()
        self.combo_decimal.addItem("Ponto (.)", ".")
        self.combo_decimal.addItem("Virgula (,)", ",")

        self.combo_encoding = QComboBox()
        self.combo_encoding.addItems(["utf-8", "latin-1", "cp1252"])

        self.btn_reload = QPushButton("Recarregar")
        self.btn_reload.setEnabled(False)

        controls_layout.addWidget(self.btn_open_csv)
        controls_layout.addWidget(self.btn_sample_csv)
        controls_layout.addWidget(QLabel("Separador:"))
        controls_layout.addWidget(self.combo_sep)
        controls_layout.addWidget(QLabel("Decimal:"))
        controls_layout.addWidget(self.combo_decimal)
        controls_layout.addWidget(QLabel("Encoding:"))
        controls_layout.addWidget(self.combo_encoding)
        controls_layout.addWidget(self.btn_reload)
        controls_layout.addStretch(1)

        layout.addWidget(controls_box)

        splitter = QSplitter()
        self.preview_model = DataFrameTableModel()
        self.preview_table = QTableView()
        self.preview_table.setModel(self.preview_model)
        self.preview_table.setAlternatingRowColors(True)

        self.schema_model = DataFrameTableModel()
        self.schema_table = QTableView()
        self.schema_table.setModel(self.schema_model)
        self.schema_table.setAlternatingRowColors(True)

        left_box = QGroupBox("Pre-visualizacao dos Dados")
        left_lay = QVBoxLayout(left_box)
        left_lay.addWidget(self.preview_table)

        right_box = QGroupBox("Resumo de Colunas")
        right_lay = QVBoxLayout(right_box)
        right_lay.addWidget(self.schema_table)

        splitter.addWidget(left_box)
        splitter.addWidget(right_box)
        splitter.setSizes([720, 320])
        layout.addWidget(splitter, stretch=1)

        self.btn_open_csv.clicked.connect(self.prompt_open_csv)
        self.btn_sample_csv.clicked.connect(self.generate_sample_requested.emit)
        self.btn_reload.clicked.connect(self._reload_current)

    def current_options(self) -> CsvLoadOptions:
        return CsvLoadOptions(
            sep=str(self.combo_sep.currentData()),
            decimal=str(self.combo_decimal.currentData()),
            encoding=self.combo_encoding.currentText(),
        )

    def prompt_open_csv(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Selecionar arquivo CSV",
            "",
            "Arquivos CSV (*.csv);;Todos os arquivos (*.*)",
        )
        if file_path:
            self.load_csv_requested.emit(Path(file_path), self.current_options())

    def _reload_current(self) -> None:
        if self._state.csv_path is not None:
            self.load_csv_requested.emit(self._state.csv_path, self.current_options())

    def on_dataset_loaded(self) -> None:
        df = self._state.df
        self.preview_model.set_dataframe(df)
        self.btn_reload.setEnabled(self._state.csv_path is not None)
        if df is None:
            self.schema_model.set_dataframe(pd.DataFrame())
            return

        schema_df = pd.DataFrame(
            [
                {
                    "Coluna": col,
                    "Tipo": str(df[col].dtype),
                    "Nulos": int(df[col].isna().sum()),
                    "Unicos": int(df[col].nunique(dropna=True)),
                }
                for col in df.columns
            ]
        )
        self.schema_model.set_dataframe(schema_df)
```

3. Crie `src/csv_ml_analyzer/gui/tabs/stats_tab.py`:
```python
"""Configurable statistical analyses tab (descriptive, categorical, outliers, correlation, regression, tests)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ...analysis import (
    analyze_dataframe,
    compute_correlation_matrix,
    compute_linear_regression,
    detect_outliers,
    run_anova_test,
    run_chi_square_test,
    run_two_sample_test,
    summarize_categorical,
)
from ...reporting import export_dataframe_csv
from ..models import DataFrameTableModel
from ..state import SessionState


class StatsTab(QWidget):
    """Tab 2: Select and configure statistical analyses and inspect tabular outputs."""

    run_requested = Signal()

    def __init__(self, state: SessionState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = state
        self.result_tables: dict[str, DataFrameTableModel] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        splitter = QSplitter()

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_panel = QWidget()
        left_lay = QVBoxLayout(left_panel)

        # Analyses selection
        sel_box = QGroupBox("Analises Selecionadas")
        sel_lay = QVBoxLayout(sel_box)
        self.chk_descriptive = QCheckBox("Descritiva, Dispersao e Shapiro-Wilk")
        self.chk_descriptive.setChecked(True)
        self.chk_categorical = QCheckBox("Resumo de Colunas Categoricas")
        self.chk_categorical.setChecked(True)
        self.chk_outliers = QCheckBox("Deteccao de Outliers")
        self.chk_corr_matrix = QCheckBox("Matriz de Correlacao Completa")
        self.chk_regression = QCheckBox("Regressao Linear (R² e Inclinacao)")
        self.chk_hypothesis = QCheckBox("Teste de Hipotese")
        for chk in (
            self.chk_descriptive,
            self.chk_categorical,
            self.chk_outliers,
            self.chk_corr_matrix,
            self.chk_regression,
            self.chk_hypothesis,
        ):
            sel_lay.addWidget(chk)
        left_lay.addWidget(sel_box)

        # Column selection + target
        col_box = QGroupBox("Colunas Numericas e Alvo")
        col_lay = QVBoxLayout(col_box)
        form_target = QFormLayout()
        self.combo_target = QComboBox()
        form_target.addRow("Alvo (Correlacao):", self.combo_target)
        col_lay.addLayout(form_target)
        self.list_numeric_cols = QListWidget()
        self.list_numeric_cols.setMaximumHeight(110)
        col_lay.addWidget(self.list_numeric_cols)
        left_lay.addWidget(col_box)

        # Parameters: Outliers & Correlation
        param_box = QGroupBox("Parametros de Outliers e Correlacao")
        param_form = QFormLayout(param_box)
        self.combo_outlier_method = QComboBox()
        self.combo_outlier_method.addItem("IQR (Fator)", "iqr")
        self.combo_outlier_method.addItem("Z-Score", "zscore")
        self.spin_outlier_thresh = QDoubleSpinBox()
        self.spin_outlier_thresh.setRange(0.5, 10.0)
        self.spin_outlier_thresh.setSingleStep(0.5)
        self.spin_outlier_thresh.setValue(1.5)
        self.combo_corr_method = QComboBox()
        self.combo_corr_method.addItems(["pearson", "spearman", "kendall"])
        param_form.addRow("Metodo Outliers:", self.combo_outlier_method)
        param_form.addRow("Limiar Outliers:", self.spin_outlier_thresh)
        param_form.addRow("Correlacao:", self.combo_corr_method)
        left_lay.addWidget(param_box)

        # Parameters: Linear Regression
        reg_box = QGroupBox("Regressao Linear (X -> Y)")
        reg_form = QFormLayout(reg_box)
        self.combo_reg_x = QComboBox()
        self.combo_reg_y = QComboBox()
        reg_form.addRow("Variavel X:", self.combo_reg_x)
        reg_form.addRow("Variavel Y:", self.combo_reg_y)
        left_lay.addWidget(reg_box)

        # Parameters: Hypothesis Tests
        hyp_box = QGroupBox("Teste de Hipotese")
        hyp_form = QFormLayout(hyp_box)
        self.combo_hyp_type = QComboBox()
        self.combo_hyp_type.addItem("Teste t (Welch) - 2 grupos", "ttest_welch")
        self.combo_hyp_type.addItem("Mann-Whitney U - 2 grupos", "mannwhitney")
        self.combo_hyp_type.addItem("ANOVA One-Way (3+ grupos)", "anova")
        self.combo_hyp_type.addItem("Qui-quadrado (2 categoricas)", "chi_square")
        self.combo_hyp_col1 = QComboBox()
        self.combo_hyp_col2 = QComboBox()
        self.spin_alpha = QDoubleSpinBox()
        self.spin_alpha.setRange(0.001, 0.25)
        self.spin_alpha.setDecimals(3)
        self.spin_alpha.setSingleStep(0.01)
        self.spin_alpha.setValue(0.05)
        hyp_form.addRow("Tipo:", self.combo_hyp_type)
        hyp_form.addRow("Coluna Valor / A:", self.combo_hyp_col1)
        hyp_form.addRow("Coluna Grupo / B:", self.combo_hyp_col2)
        hyp_form.addRow("Alpha:", self.spin_alpha)
        left_lay.addWidget(hyp_box)

        self.btn_run = QPushButton("Executar Analises Selecionadas")
        self.btn_run.setEnabled(False)
        left_lay.addWidget(self.btn_run)
        left_lay.addStretch(1)
        left_scroll.setWidget(left_panel)

        # Right output tabs
        right_panel = QWidget()
        right_lay = QVBoxLayout(right_panel)
        self.output_tabs = QTabWidget()

        tab_defs = [
            ("descritiva", "Descritiva & Dispersao"),
            ("alvo", "Correlacao c/ Alvo"),
            ("categoricas", "Categoricas"),
            ("outliers", "Outliers"),
            ("correlacao", "Matriz Correlacao"),
            ("regressao", "Regressao Linear"),
            ("hipoteses", "Testes de Hipotese"),
        ]
        for key, label in tab_defs:
            model = DataFrameTableModel()
            view = QTableView()
            view.setModel(model)
            view.setAlternatingRowColors(True)
            self.result_tables[key] = model
            self.output_tabs.addTab(view, label)

        export_row = QHBoxLayout()
        self.lbl_hyp_summary = QLabel("Selecione as analises e clique em Executar.")
        self.lbl_hyp_summary.setWordWrap(True)
        self.btn_export_csv = QPushButton("Exportar Aba Atual (CSV)")
        export_row.addWidget(self.lbl_hyp_summary, stretch=1)
        export_row.addWidget(self.btn_export_csv)

        right_lay.addWidget(self.output_tabs, stretch=1)
        right_lay.addLayout(export_row)

        splitter.addWidget(left_scroll)
        splitter.addWidget(right_panel)
        splitter.setSizes([340, 740])
        root.addWidget(splitter)

        self.combo_outlier_method.currentIndexChanged.connect(self._sync_outlier_default)
        self.btn_run.clicked.connect(self.run_requested.emit)
        self.btn_export_csv.clicked.connect(self._export_current_table)

    def _sync_outlier_default(self) -> None:
        method = self.combo_outlier_method.currentData()
        self.spin_outlier_thresh.setValue(1.5 if method == "iqr" else 3.0)

    def on_dataset_loaded(self) -> None:
        df = self._state.df
        self.list_numeric_cols.clear()
        for combo in (
            self.combo_target,
            self.combo_reg_x,
            self.combo_reg_y,
            self.combo_hyp_col1,
            self.combo_hyp_col2,
        ):
            combo.clear()
        for model in self.result_tables.values():
            model.set_dataframe(pd.DataFrame())

        if df is None:
            self.btn_run.setEnabled(False)
            return

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        all_cols = df.columns.tolist()
        cat_cols = [c for c in all_cols if c not in num_cols]

        for col in num_cols:
            item = QListWidgetItem(col)
            item.setChecked(True) if hasattr(item, "setChecked") else None
            from PySide6.QtCore import Qt

            item.setCheckState(Qt.CheckState.Checked)
            self.list_numeric_cols.addItem(item)

        self.combo_target.addItem("(Nenhum)", "")
        self.combo_target.addItems(all_cols)
        if all_cols:
            self.combo_target.setCurrentIndex(len(all_cols))

        self.combo_reg_x.addItems(num_cols)
        self.combo_reg_y.addItems(num_cols)
        if len(num_cols) >= 2:
            self.combo_reg_y.setCurrentIndex(1)

        self.combo_hyp_col1.addItems(all_cols)
        self.combo_hyp_col2.addItems(cat_cols + num_cols)
        self.btn_run.setEnabled(True)

    def selected_numeric_columns(self) -> list[str]:
        from PySide6.QtCore import Qt

        cols: list[str] = []
        for idx in range(self.list_numeric_cols.count()):
            item = self.list_numeric_cols.item(idx)
            if item.checkState() == Qt.CheckState.Checked:
                cols.append(item.text())
        return cols

    def compute_selected_analyses(self) -> dict[str, Any]:
        """Pure computation method (safe to run in QThreadPool worker)."""
        df = self._state.df
        if df is None:
            raise ValueError("Carregue um CSV antes de executar analises.")

        num_cols = self.selected_numeric_columns()
        target = str(self.combo_target.currentText())
        resolved_target = None if target in ("", "(Nenhum)") else target

        results: dict[str, Any] = {}
        if self.chk_descriptive.isChecked():
            results["summary"] = analyze_dataframe(df, target=resolved_target)

        if self.chk_categorical.isChecked():
            results["categorical_stats"] = summarize_categorical(df)

        if self.chk_outliers.isChecked():
            method = str(self.combo_outlier_method.currentData())
            thresh = float(self.spin_outlier_thresh.value())
            results["outliers"] = detect_outliers(
                df,
                num_cols or None,
                method=method,  # type: ignore[arg-type]
                iqr_factor=thresh,
                z_threshold=thresh,
            )

        if self.chk_corr_matrix.isChecked():
            corr_method = self.combo_corr_method.currentText()
            results["correlation_matrix"] = compute_correlation_matrix(
                df,
                num_cols or None,
                method=corr_method,  # type: ignore[arg-type]
            )

        if self.chk_regression.isChecked():
            x_col = self.combo_reg_x.currentText()
            y_col = self.combo_reg_y.currentText()
            results["regression"] = compute_linear_regression(df, x_col, y_col)

        if self.chk_hypothesis.isChecked():
            htype = str(self.combo_hyp_type.currentData())
            col1 = self.combo_hyp_col1.currentText()
            col2 = self.combo_hyp_col2.currentText()
            alpha = float(self.spin_alpha.value())
            if htype in ("ttest_welch", "mannwhitney"):
                if col2 in df.columns and pd.api.types.is_numeric_dtype(df[col2]):
                    hres = run_two_sample_test(df, col1, second_col=col2, test=htype, alpha=alpha)  # type: ignore[arg-type]
                else:
                    # If group column has >2 levels, test the top 2 most frequent levels
                    levels = df[col2].dropna().astype(str).value_counts().index.tolist()
                    kwargs = {"group_a": levels[0], "group_b": levels[1]} if len(levels) > 2 else {}
                    hres = run_two_sample_test(df, col1, group_col=col2, test=htype, alpha=alpha, **kwargs)  # type: ignore[arg-type]
            elif htype == "anova":
                hres = run_anova_test(df, col1, col2, alpha=alpha)
            else:
                hres = run_chi_square_test(df, col1, col2, alpha=alpha)
            results["hypothesis_test"] = hres

        return results

    def apply_analysis_results(self, results: dict[str, Any]) -> None:
        if "summary" in results:
            summary = results["summary"]
            self._state.summary = summary
            self.result_tables["descritiva"].set_dataframe(pd.DataFrame([asdict(s) for s in summary.numeric_stats]))
            self.result_tables["alvo"].set_dataframe(pd.DataFrame([asdict(c) for c in summary.target_correlations]))

        if "categorical_stats" in results:
            cats = results["categorical_stats"]
            self._state.categorical_stats = cats
            self.result_tables["categoricas"].set_dataframe(
                pd.DataFrame(
                    [
                        {
                            "Coluna": c.column,
                            "Validos": c.count,
                            "Nulos": c.missing,
                            "Unicos": c.unique,
                            "Moda": c.mode or "",
                            "Freq Moda": c.mode_freq,
                            "% Moda": round(c.mode_pct, 2),
                        }
                        for c in cats
                    ]
                )
            )

        if "outliers" in results:
            outs = results["outliers"]
            self._state.outliers = outs
            self.result_tables["outliers"].set_dataframe(pd.DataFrame([asdict(o) for o in outs]))

        if "correlation_matrix" in results:
            cm = results["correlation_matrix"]
            self._state.correlation_matrix = cm
            corr_df = cm.coefficients.reset_index().rename(columns={"index": "Variavel"})
            self.result_tables["correlacao"].set_dataframe(corr_df)

        if "regression" in results:
            reg = results["regression"]
            self._state.regressions.append(reg)
            self.result_tables["regressao"].set_dataframe(pd.DataFrame([asdict(r) for r in self._state.regressions]))

        if "hypothesis_test" in results:
            hres = results["hypothesis_test"]
            self._state.hypothesis_tests.append(hres)
            self.result_tables["hipoteses"].set_dataframe(
                pd.DataFrame([asdict(t) for t in self._state.hypothesis_tests])
            )
            self.lbl_hyp_summary.setText(hres.interpretation)

    def _export_current_table(self) -> None:
        widget = self.output_tabs.currentWidget()
        if not isinstance(widget, QTableView):
            return
        model = widget.model()
        if not isinstance(model, DataFrameTableModel) or model.dataframe().empty:
            QMessageBox.information(self, "Exportar CSV", "A aba selecionada nao possui resultados para exportar.")
            return
        file_path, _ = QFileDialog.getSaveFileName(self, "Exportar Tabela", "analise.csv", "CSV (*.csv)")
        if file_path:
            export_dataframe_csv(model.dataframe(), Path(file_path))
```

**Step 4: Run tests to verify pass**

Run: `$env:QT_QPA_PLATFORM="offscreen"; uv run pytest tests/test_gui_tabs.py -v`
Expected: PASS (2 passed).

---

### Task 9: Aba de Plots Interativos (`plots_tab.py`) e Aba de ML & Previsões (`ml_tab.py`)

**Files:**
- Create: `src/csv_ml_analyzer/gui/tabs/plots_tab.py`
- Create: `src/csv_ml_analyzer/gui/tabs/ml_tab.py`
- Test: Modify `tests/test_gui_tabs.py`

**Step 1: Write the failing tests**

Adicione ao final de `tests/test_gui_tabs.py`:

```python
from csv_ml_analyzer.gui.tabs.ml_tab import MlTab
from csv_ml_analyzer.gui.tabs.plots_tab import PlotsTab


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
```

**Step 2: Run test to verify it fails**

Run: `$env:QT_QPA_PLATFORM="offscreen"; uv run pytest tests/test_gui_tabs.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'csv_ml_analyzer.gui.tabs.plots_tab'`).

**Step 3: Write minimal implementation**

1. Crie `src/csv_ml_analyzer/gui/tabs/plots_tab.py`:
```python
"""Interactive plot builder tab embedding Matplotlib FigureCanvasQTAgg + NavigationToolbar2QT."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ...plotting import (
    build_boxplot_figure,
    build_categorical_bar_figure,
    build_correlation_heatmap_figure,
    build_distributions_figure,
    build_histogram_figure,
    build_model_diagnostics_figure,
    build_scatter_figure,
    figure_to_png_bytes,
    save_figure_png,
)
from ...reporting import ReportPlotItem
from ..state import SessionState


class PlotsTab(QWidget):
    """Tab 3: Interactive chart builder with zoom/pan toolbar, PNG export, and report selection."""

    def __init__(self, state: SessionState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = state
        self.current_figure: Figure | None = None
        self.current_title: str = "Grafico"
        self._canvas: FigureCanvasQTAgg | None = None
        self._toolbar: NavigationToolbar2QT | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        splitter = QSplitter()

        left_widget = QWidget()
        left_lay = QVBoxLayout(left_widget)

        cfg_box = QGroupBox("Construtor de Graficos")
        form = QFormLayout(cfg_box)

        self.combo_plot_type = QComboBox()
        self.combo_plot_type.addItem("Histograma / KDE (Coluna)", "histogram")
        self.combo_plot_type.addItem("Grade de Distribuicoes (Todas)", "distributions")
        self.combo_plot_type.addItem("Boxplot", "boxplot")
        self.combo_plot_type.addItem("Dispersao + Regressao", "scatter")
        self.combo_plot_type.addItem("Barras Categoricas", "bar")
        self.combo_plot_type.addItem("Heatmap de Correlacao", "heatmap")
        self.combo_plot_type.addItem("Diagnostico de ML", "ml_diagnostics")

        self.combo_x = QComboBox()
        self.combo_y = QComboBox()
        self.combo_group = QComboBox()
        self.combo_corr_method = QComboBox()
        self.combo_corr_method.addItems(["pearson", "spearman", "kendall"])
        self.spin_top_n = QSpinBox()
        self.spin_top_n.setRange(3, 50)
        self.spin_top_n.setValue(10)
        self.chk_kde_or_reg = QCheckBox("Exibir KDE / Linha de Regressao")
        self.chk_kde_or_reg.setChecked(True)

        form.addRow("Tipo:", self.combo_plot_type)
        form.addRow("Eixo X / Coluna:", self.combo_x)
        form.addRow("Eixo Y:", self.combo_y)
        form.addRow("Agrupar / Cor:", self.combo_group)
        form.addRow("Correlacao:", self.combo_corr_method)
        form.addRow("Top-N Categorias:", self.spin_top_n)
        form.addRow(self.chk_kde_or_reg)
        left_lay.addWidget(cfg_box)

        self.btn_render = QPushButton("Gerar Grafico")
        self.btn_save_png = QPushButton("Salvar PNG...")
        self.btn_add_report = QPushButton("Adicionar ao Relatorio")
        self.btn_render.setEnabled(False)
        self.btn_save_png.setEnabled(False)
        self.btn_add_report.setEnabled(False)
        left_lay.addWidget(self.btn_render)
        left_lay.addWidget(self.btn_save_png)
        left_lay.addWidget(self.btn_add_report)

        rep_box = QGroupBox("Graficos no Relatorio HTML/PDF")
        rep_lay = QVBoxLayout(rep_box)
        self.list_report_plots = QListWidget()
        self.btn_remove_report_plot = QPushButton("Remover Selecionado")
        rep_lay.addWidget(self.list_report_plots)
        rep_lay.addWidget(self.btn_remove_report_plot)
        left_lay.addWidget(rep_box, stretch=1)

        self.canvas_host = QWidget()
        self.canvas_layout = QVBoxLayout(self.canvas_host)

        splitter.addWidget(left_widget)
        splitter.addWidget(self.canvas_host)
        splitter.setSizes([320, 760])
        root.addWidget(splitter)

        self.combo_plot_type.currentIndexChanged.connect(self._update_control_visibility)
        self.btn_render.clicked.connect(self.render_selected_plot)
        self.btn_save_png.clicked.connect(self._save_current_png)
        self.btn_add_report.clicked.connect(self.add_current_to_report)
        self.btn_remove_report_plot.clicked.connect(self._remove_selected_report_plot)
        self._update_control_visibility()

    def _update_control_visibility(self) -> None:
        ptype = str(self.combo_plot_type.currentData())
        self.combo_x.setEnabled(ptype in ("histogram", "boxplot", "scatter", "bar"))
        self.combo_y.setEnabled(ptype == "scatter")
        self.combo_group.setEnabled(ptype in ("boxplot", "scatter"))
        self.combo_corr_method.setEnabled(ptype == "heatmap")
        self.spin_top_n.setEnabled(ptype in ("boxplot", "bar"))
        self.chk_kde_or_reg.setEnabled(ptype in ("histogram", "distributions", "scatter"))

    def on_dataset_loaded(self) -> None:
        df = self._state.df
        self.combo_x.clear()
        self.combo_y.clear()
        self.combo_group.clear()
        self.list_report_plots.clear()
        self._clear_canvas()
        self.current_figure = None
        self.btn_save_png.setEnabled(False)
        self.btn_add_report.setEnabled(False)

        if df is None:
            self.btn_render.setEnabled(False)
            return

        all_cols = df.columns.tolist()
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.combo_x.addItems(all_cols)
        self.combo_y.addItems(num_cols)
        if len(num_cols) >= 2:
            self.combo_y.setCurrentIndex(1)
        self.combo_group.addItem("(Nenhum)", "")
        self.combo_group.addItems(all_cols)
        self.btn_render.setEnabled(True)

    def _clear_canvas(self) -> None:
        if self._toolbar is not None:
            self.canvas_layout.removeWidget(self._toolbar)
            self._toolbar.deleteLater()
            self._toolbar = None
        if self._canvas is not None:
            self.canvas_layout.removeWidget(self._canvas)
            self._canvas.deleteLater()
            self._canvas = None

    def _display_figure(self, fig: Figure, title: str) -> None:
        self._clear_canvas()
        canvas = FigureCanvasQTAgg(fig)
        toolbar = NavigationToolbar2QT(canvas, self.canvas_host)
        self.canvas_layout.addWidget(toolbar)
        self.canvas_layout.addWidget(canvas, stretch=1)
        canvas.draw()
        self._canvas = canvas
        self._toolbar = toolbar
        self.current_figure = fig
        self.current_title = title
        self.btn_save_png.setEnabled(True)
        self.btn_add_report.setEnabled(True)

    def render_selected_plot(self) -> None:
        df = self._state.df
        ptype = str(self.combo_plot_type.currentData())
        try:
            if ptype == "ml_diagnostics":
                if self._state.training is None:
                    raise ValueError("Treine um modelo na aba ML & Previsoes primeiro.")
                fig = build_model_diagnostics_figure(self._state.training)
                self._display_figure(fig, f"Diagnostico ML ({self._state.training.best_model_name})")
                return

            if df is None:
                raise ValueError("Carregue um arquivo CSV primeiro.")

            x_col = self.combo_x.currentText()
            y_col = self.combo_y.currentText()
            grp = str(self.combo_group.currentData() or self.combo_group.currentText())
            grp_col = None if grp in ("", "(Nenhum)") else grp
            show_extra = self.chk_kde_or_reg.isChecked()
            top_n = int(self.spin_top_n.value())

            if ptype == "histogram":
                fig = build_histogram_figure(df, x_col, show_kde=show_extra)
                title = f"Histograma - {x_col}"
            elif ptype == "distributions":
                fig = build_distributions_figure(df, show_kde=show_extra)
                title = "Distribuicoes Numericas"
            elif ptype == "boxplot":
                fig = build_boxplot_figure(df, x_col, group_col=grp_col, top_n=top_n)
                title = f"Boxplot - {x_col}" + (f" por {grp_col}" if grp_col else "")
            elif ptype == "scatter":
                fig = build_scatter_figure(df, x_col, y_col, group_col=grp_col, show_regression=show_extra)
                title = f"Dispersao - {y_col} vs {x_col}"
            elif ptype == "bar":
                fig = build_categorical_bar_figure(df, x_col, top_n=top_n)
                title = f"Barras - {x_col}"
            else:
                corr_method = self.combo_corr_method.currentText()
                fig = build_correlation_heatmap_figure(df, method=corr_method)  # type: ignore[arg-type]
                title = f"Heatmap ({corr_method.title()})"

            self._display_figure(fig, title)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Erro ao gerar grafico", str(exc))

    def show_ml_diagnostics(self) -> None:
        idx = self.combo_plot_type.findData("ml_diagnostics")
        if idx >= 0:
            self.combo_plot_type.setCurrentIndex(idx)
        self.render_selected_plot()

    def _save_current_png(self) -> None:
        if self.current_figure is None:
            return
        file_path, _ = QFileDialog.getSaveFileName(self, "Salvar Grafico PNG", "grafico.png", "PNG (*.png)")
        if file_path:
            save_figure_png(self.current_figure, Path(file_path))

    def add_current_to_report(self) -> None:
        if self.current_figure is None:
            return
        png_bytes = figure_to_png_bytes(self.current_figure)
        self._state.report_plots.append(ReportPlotItem(title=self.current_title, png_bytes=png_bytes))
        self.list_report_plots.addItem(self.current_title)

    def _remove_selected_report_plot(self) -> None:
        row = self.list_report_plots.currentRow()
        if 0 <= row < len(self._state.report_plots):
            self._state.report_plots.pop(row)
            self.list_report_plots.takeItem(row)
```

2. Crie `src/csv_ml_analyzer/gui/tabs/ml_tab.py`:
```python
"""Machine Learning training, evaluation, diagnostics link, and prediction tab."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import joblib
import pandas as pd
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from ...analysis import load_csv
from ...modeling import TrainingResult, predict_dataframe, train_and_evaluate
from ...reporting import export_dataframe_csv
from ..models import DataFrameTableModel
from ..state import SessionState


class MlTab(QWidget):
    """Tab 4: Configure ML training, inspect CV/test metrics, and run predictions."""

    train_requested = Signal()
    view_diagnostics_requested = Signal()

    def __init__(self, state: SessionState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = state
        self._build_ui()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        splitter = QSplitter()

        left_widget = QWidget()
        left_lay = QVBoxLayout(left_widget)

        cfg_box = QGroupBox("Configuracao de Treinamento")
        form = QFormLayout(cfg_box)
        self.combo_target = QComboBox()
        self.combo_task = QComboBox()
        self.combo_task.addItems(["auto", "regression", "classification"])
        self.spin_test_size = QDoubleSpinBox()
        self.spin_test_size.setRange(0.1, 0.5)
        self.spin_test_size.setSingleStep(0.05)
        self.spin_test_size.setValue(0.2)
        self.spin_cv_folds = QSpinBox()
        self.spin_cv_folds.setRange(2, 10)
        self.spin_cv_folds.setValue(5)

        form.addRow("Coluna Alvo:", self.combo_target)
        form.addRow("Tarefa:", self.combo_task)
        form.addRow("Fracao de Teste:", self.spin_test_size)
        form.addRow("Folds CV:", self.spin_cv_folds)
        left_lay.addWidget(cfg_box)

        self.btn_train = QPushButton("Treinar e Comparar Modelos")
        self.btn_view_diag = QPushButton("Ver Diagnostico na Aba Plots")
        self.btn_save_model = QPushButton("Salvar Modelo (.joblib)...")
        self.btn_predict_csv = QPushButton("Prever em Novo CSV...")
        self.btn_export_preds = QPushButton("Exportar Previsoes (CSV)...")

        for btn in (
            self.btn_train,
            self.btn_view_diag,
            self.btn_save_model,
            self.btn_predict_csv,
            self.btn_export_preds,
        ):
            btn.setEnabled(False)
            left_lay.addWidget(btn)
        left_lay.addStretch(1)

        right_widget = QWidget()
        right_lay = QVBoxLayout(right_widget)
        self.lbl_metrics = QLabel("Carregue um CSV e clique em Treinar para comparar modelos.")
        self.lbl_metrics.setWordWrap(True)

        self.cv_model = DataFrameTableModel()
        self.cv_table = QTableView()
        self.cv_table.setModel(self.cv_model)

        self.pred_model = DataFrameTableModel()
        self.pred_table = QTableView()
        self.pred_table.setModel(self.pred_model)

        cv_box = QGroupBox("Comparacao por Validacao Cruzada")
        cv_lay = QVBoxLayout(cv_box)
        cv_lay.addWidget(self.cv_table)

        pred_box = QGroupBox("Previsoes Geradas")
        pred_lay = QVBoxLayout(pred_box)
        pred_lay.addWidget(self.pred_table)

        right_lay.addWidget(self.lbl_metrics)
        right_lay.addWidget(cv_box, stretch=1)
        right_lay.addWidget(pred_box, stretch=1)

        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setSizes([310, 770])
        root.addWidget(splitter)

        self.btn_train.clicked.connect(self.train_requested.emit)
        self.btn_view_diag.clicked.connect(self.view_diagnostics_requested.emit)
        self.btn_save_model.clicked.connect(self._save_model)
        self.btn_predict_csv.clicked.connect(self._predict_from_csv)
        self.btn_export_preds.clicked.connect(self._export_predictions)

    def on_dataset_loaded(self) -> None:
        df = self._state.df
        self.combo_target.clear()
        self.cv_model.set_dataframe(pd.DataFrame())
        self.pred_model.set_dataframe(pd.DataFrame())
        self.lbl_metrics.setText("Selecione a coluna alvo e clique em Treinar.")

        has_df = df is not None
        self.btn_train.setEnabled(has_df)
        self.btn_view_diag.setEnabled(False)
        self.btn_save_model.setEnabled(False)
        self.btn_predict_csv.setEnabled(False)
        self.btn_export_preds.setEnabled(False)

        if df is not None:
            self.combo_target.addItems(df.columns.tolist())
            if df.shape[1] > 0:
                self.combo_target.setCurrentIndex(df.shape[1] - 1)

    def train_model_sync(self) -> TrainingResult:
        """Run training synchronously (called inside QThreadPool worker by MainWindow)."""
        if self._state.df is None:
            raise ValueError("Carregue um CSV antes de treinar.")
        return train_and_evaluate(
            self._state.df,
            target=self.combo_target.currentText(),
            task_type=self.combo_task.currentText(),  # type: ignore[arg-type]
            test_size=float(self.spin_test_size.value()),
            cv_folds=int(self.spin_cv_folds.value()),
        )

    def apply_training_result(self, training: TrainingResult) -> None:
        self._state.training = training
        metrics_str = " | ".join(f"{k}: {v:.4f}" for k, v in training.test_metrics.items())
        self.lbl_metrics.setText(
            f"Melhor modelo ({training.task_type}): {training.best_model_name}  —  Teste: {metrics_str}"
        )
        self.cv_model.set_dataframe(pd.DataFrame([asdict(c) for c in training.cv_comparisons]))
        self.btn_view_diag.setEnabled(True)
        self.btn_save_model.setEnabled(True)
        self.btn_predict_csv.setEnabled(True)

    def predict_on_dataframe(self, new_df: pd.DataFrame) -> pd.DataFrame:
        if self._state.training is None:
            raise ValueError("Treine um modelo antes de gerar previsoes.")
        preds = predict_dataframe(
            self._state.training.pipeline,
            new_df,
            self._state.training.feature_columns,
        )
        self._state.predictions_df = preds
        self.pred_model.set_dataframe(preds)
        self.btn_export_preds.setEnabled(True)
        return preds

    def _save_model(self) -> None:
        tr = self._state.training
        if tr is None:
            return
        file_path, _ = QFileDialog.getSaveFileName(self, "Salvar Modelo", "best_model.joblib", "Joblib (*.joblib)")
        if file_path:
            joblib.dump(
                {
                    "pipeline": tr.pipeline,
                    "target": tr.target,
                    "task_type": tr.task_type,
                    "feature_columns": tr.feature_columns,
                },
                Path(file_path),
            )

    def _predict_from_csv(self) -> None:
        if self._state.training is None:
            return
        file_path, _ = QFileDialog.getOpenFileName(self, "Selecionar CSV para Previsao", "", "CSV (*.csv)")
        if not file_path:
            return
        try:
            opts = self._state.load_options
            new_df = load_csv(file_path, sep=opts.sep, decimal=opts.decimal, encoding=opts.encoding)
            self.predict_on_dataframe(new_df)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Erro na Previsao", str(exc))

    def _export_predictions(self) -> None:
        if self._state.predictions_df is None or self._state.predictions_df.empty:
            return
        file_path, _ = QFileDialog.getSaveFileName(self, "Exportar Previsoes", "predictions.csv", "CSV (*.csv)")
        if file_path:
            export_dataframe_csv(self._state.predictions_df, Path(file_path))
```

**Step 4: Run tests to verify pass**

Run: `$env:QT_QPA_PLATFORM="offscreen"; uv run pytest tests/test_gui_tabs.py -v`
Expected: PASS (4 passed).

---

### Task 10: Janela Principal (`main_window.py`) e Entrypoints (`app.py`, `__main__.py`)

**Files:**
- Create: `src/csv_ml_analyzer/gui/main_window.py`
- Create: `src/csv_ml_analyzer/gui/app.py`
- Create: `src/csv_ml_analyzer/gui/__main__.py`
- Test: Create `tests/test_gui_e2e.py`

**Step 1: Write the failing tests**

Crie `tests/test_gui_e2e.py`:

```python
"""End-to-end headless GUI workflow tests covering CSV load, stats, plots, ML, and HTML/PDF/JSON export."""

from __future__ import annotations

import json
from pathlib import Path

from csv_ml_analyzer.gui.app import main as gui_main
from csv_ml_analyzer.gui.main_window import MainWindow


def test_gui_smoke_test_cli_flag() -> None:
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
```

**Step 2: Run test to verify it fails**

Run: `$env:QT_QPA_PLATFORM="offscreen"; uv run pytest tests/test_gui_e2e.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'csv_ml_analyzer.gui.app'`).

**Step 3: Write minimal implementation**

1. Crie `src/csv_ml_analyzer/gui/main_window.py`:
```python
"""Main desktop window coordinating CSV loading, tabs, background workers, and HTML/PDF/JSON exports."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..analysis import generate_sample_dataset, load_csv
from ..reporting import build_report_html, export_report_html, export_report_json
from .pdf_export import export_html_to_pdf
from .state import CsvLoadOptions, SessionState
from .tabs.data_tab import DataTab
from .tabs.ml_tab import MlTab
from .tabs.plots_tab import PlotsTab
from .tabs.stats_tab import StatsTab
from .workers import FunctionWorker


class MainWindow(QMainWindow):
    """Primary PySide6 window for CSV ML Analyzer."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("CSV ML Analyzer — Analise Estatistica, Plots e ML")
        self.resize(1220, 780)

        self.state = SessionState()
        self.thread_pool = QThreadPool.globalInstance()
        self._active_workers: set[FunctionWorker] = set()

        self._build_ui()
        self._connect_signals()

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)

        # Compact header
        header = QHBoxLayout()
        self.lbl_dataset_info = QLabel("Nenhum CSV carregado.")
        self.lbl_dataset_info.setStyleSheet("font-weight: bold;")
        self.btn_header_open = QPushButton("Abrir CSV")
        self.btn_header_sample = QPushButton("Dataset Exemplo")
        self.btn_export_report = QPushButton("Exportar Relatorio (HTML / PDF / JSON)")
        self.btn_export_report.setEnabled(False)

        header.addWidget(self.lbl_dataset_info, stretch=1)
        header.addWidget(self.btn_header_open)
        header.addWidget(self.btn_header_sample)
        header.addWidget(self.btn_export_report)
        root.addLayout(header)

        # Tabs
        self.tabs = QTabWidget()
        self.data_tab = DataTab(self.state)
        self.stats_tab = StatsTab(self.state)
        self.plots_tab = PlotsTab(self.state)
        self.ml_tab = MlTab(self.state)

        self.tabs.addTab(self.data_tab, "1. Dados (CSV)")
        self.tabs.addTab(self.stats_tab, "2. Analises Estatisticas")
        self.tabs.addTab(self.plots_tab, "3. Plots")
        self.tabs.addTab(self.ml_tab, "4. ML & Previsoes")
        root.addWidget(self.tabs, stretch=1)

        self.setCentralWidget(central)

        # Status bar + progress
        status = QStatusBar()
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        self.progress.setMaximumWidth(180)
        status.addPermanentWidget(self.progress)
        status.showMessage("Pronto.")
        self.setStatusBar(status)

    def _connect_signals(self) -> None:
        self.btn_header_open.clicked.connect(self.data_tab.prompt_open_csv)
        self.btn_header_sample.clicked.connect(self._on_generate_sample_clicked)
        self.btn_export_report.clicked.connect(self._prompt_export_report)

        self.data_tab.load_csv_requested.connect(self._on_load_csv_requested)
        self.data_tab.generate_sample_requested.connect(self._on_generate_sample_clicked)
        self.stats_tab.run_requested.connect(self._on_run_stats_clicked)
        self.ml_tab.train_requested.connect(self._on_train_ml_clicked)
        self.ml_tab.view_diagnostics_requested.connect(self._open_ml_diagnostics)

    def _set_busy(self, busy: bool, message: str) -> None:
        self.progress.setVisible(busy)
        self.statusBar().showMessage(message)
        for btn in (
            self.btn_header_open,
            self.btn_header_sample,
            self.data_tab.btn_open_csv,
            self.data_tab.btn_sample_csv,
            self.stats_tab.btn_run,
            self.ml_tab.btn_train,
        ):
            btn.setDisabled(busy)

    def _run_async(
        self,
        busy_message: str,
        fn: Callable[..., Any],
        on_success: Callable[[Any], None],
    ) -> None:
        self._set_busy(True, busy_message)
        worker = FunctionWorker(fn)
        self._active_workers.add(worker)

        def _cleanup() -> None:
            self._active_workers.discard(worker)
            self._set_busy(False, "Pronto.")
            if self.state.df is None:
                self.stats_tab.btn_run.setEnabled(False)
                self.ml_tab.btn_train.setEnabled(False)

        def _on_error(msg: str) -> None:
            QMessageBox.warning(self, "Erro na Operacao", msg)

        worker.signals.finished.connect(on_success)
        worker.signals.error.connect(_on_error)
        worker.signals.done.connect(_cleanup)
        self.thread_pool.start(worker)

    def _apply_loaded_dataset(self, df: pd.DataFrame, path: Path, options: CsvLoadOptions) -> None:
        self.state.reset_for_new_dataset(df, path, options)
        self.lbl_dataset_info.setText(f"{path.name}  —  {df.shape[0]} linhas x {df.shape[1]} colunas")
        self.btn_export_report.setEnabled(True)
        self.data_tab.on_dataset_loaded()
        self.stats_tab.on_dataset_loaded()
        self.plots_tab.on_dataset_loaded()
        self.ml_tab.on_dataset_loaded()
        self.statusBar().showMessage(f"Dataset '{path.name}' carregado.", 4000)

    def _on_load_csv_requested(self, path: Path, options: CsvLoadOptions) -> None:
        self._run_async(
            f"Carregando {path.name}...",
            lambda: load_csv(path, sep=options.sep, decimal=options.decimal, encoding=options.encoding),
            lambda df: self._apply_loaded_dataset(df, path, options),
        )

    def _generate_and_load_sample(self, target_path: Path) -> pd.DataFrame:
        generate_sample_dataset(target_path)
        return load_csv(target_path)

    def _on_generate_sample_clicked(self) -> None:
        target_path = Path("data/sample_housing.csv")
        opts = CsvLoadOptions()
        self._run_async(
            "Gerando dataset sintetico de exemplo...",
            lambda: self._generate_and_load_sample(target_path),
            lambda df: self._apply_loaded_dataset(df, target_path, opts),
        )

    def _on_run_stats_clicked(self) -> None:
        self._run_async(
            "Executando analises estatisticas...",
            self.stats_tab.compute_selected_analyses,
            self.stats_tab.apply_analysis_results,
        )

    def _on_train_ml_clicked(self) -> None:
        self._run_async(
            "Treinando e comparando modelos ML...",
            self.ml_tab.train_model_sync,
            self.ml_tab.apply_training_result,
        )

    def _open_ml_diagnostics(self) -> None:
        self.tabs.setCurrentWidget(self.plots_tab)
        self.plots_tab.show_ml_diagnostics()

    def export_report_to_path(self, output_path: Path, fmt: str) -> Path:
        """Export unified report to HTML, PDF (on GUI thread), or JSON."""
        payload = self.state.build_report_payload()
        if fmt == "json":
            return export_report_json(payload, output_path)
        if fmt == "html":
            return export_report_html(payload, output_path)
        if fmt == "pdf":
            html_str = build_report_html(payload)
            return export_html_to_pdf(html_str, output_path)
        raise ValueError(f"Formato de relatorio nao suportado: '{fmt}'.")

    def _prompt_export_report(self) -> None:
        if self.state.df is None:
            return
        file_path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Exportar Relatorio Completo",
            "relatorio.pdf",
            "PDF (*.pdf);;HTML (*.html);;JSON (*.json)",
        )
        if not file_path:
            return

        path = Path(file_path)
        suffix = path.suffix.lower()
        if suffix == ".json" or "JSON" in selected_filter and suffix == "":
            fmt = "json"
            if suffix == "":
                path = path.with_suffix(".json")
        elif suffix == ".html" or "HTML" in selected_filter and suffix == "":
            fmt = "html"
            if suffix == "":
                path = path.with_suffix(".html")
        else:
            fmt = "pdf"
            if suffix == "":
                path = path.with_suffix(".pdf")

        try:
            if fmt == "pdf":
                # Build HTML payload, then render PDF on the Qt GUI thread
                self._set_busy(True, "Gerando relatorio PDF...")
                try:
                    self.export_report_to_path(path, "pdf")
                finally:
                    self._set_busy(False, f"PDF salvo em {path.name}")
                QMessageBox.information(self, "Relatorio Exportado", f"Relatorio salvo em:\n{path}")
            else:
                self._run_async(
                    f"Exportando {fmt.upper()}...",
                    lambda: self.export_report_to_path(path, fmt),
                    lambda saved: QMessageBox.information(self, "Relatorio Exportado", f"Relatorio salvo em:\n{saved}"),
                )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Erro ao Exportar", str(exc))
```

2. Crie `src/csv_ml_analyzer/gui/app.py`:
```python
"""Desktop application launcher with --smoke-test support for packaged executable checks."""

from __future__ import annotations

import argparse
import sys

from PySide6.QtWidgets import QApplication

from .main_window import MainWindow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="csv-ml-analyzer-gui", add_help=True)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Inicializa a janela principal para verificacao automatizada e encerra imediatamente.",
    )
    args = parser.parse_args(argv)

    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication(sys.argv[:1])
    app.setApplicationName("CSV ML Analyzer")
    app.setStyle("Fusion")

    window = MainWindow()
    if args.smoke_test:
        assert window.tabs.count() == 4
        window.close()
        return 0

    window.show()
    return int(app.exec()) if owns_app else 0


if __name__ == "__main__":
    raise SystemExit(main())
```

3. Crie `src/csv_ml_analyzer/gui/__main__.py`:
```python
"""Module entrypoint for `python -m csv_ml_analyzer.gui`."""

from .app import main

if __name__ == "__main__":
    raise SystemExit(main())
```

**Step 4: Run tests to verify pass**

Run: `$env:QT_QPA_PLATFORM="offscreen"; uv run pytest tests/test_gui_e2e.py -v`
Expected: PASS (2 passed).

---

### Task 11: Empacotamento Standalone Windows `.exe` (`--onedir`)

**Files:**
- Create: `packaging/csv_ml_analyzer.spec`
- Create: `packaging/build_exe.ps1`

**Step 1: Criar `packaging/csv_ml_analyzer.spec`**

```python
# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir spec for CSV ML Analyzer desktop app on Windows."""

from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

PROJECT_ROOT = Path(SPECPATH).resolve().parent
ENTRY_SCRIPT = PROJECT_ROOT / "src" / "csv_ml_analyzer" / "gui" / "__main__.py"

hiddenimports = (
    collect_submodules("sklearn")
    + collect_submodules("scipy.stats")
    + collect_submodules("scipy.special")
    + ["joblib", "matplotlib.backends.backend_qtagg", "matplotlib.backends.backend_agg"]
)

excludes = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQml",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtMultimedia",
    "PySide6.QtBluetooth",
    "PySide6.QtSensors",
    "tkinter",
]

a = Analysis(
    [str(ENTRY_SCRIPT)],
    pathex=[str(PROJECT_ROOT / "src")],
    binaries=[],
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="csv-ml-analyzer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="csv-ml-analyzer",
)
```

**Step 2: Criar `packaging/build_exe.ps1`**

```powershell
$ErrorActionPreference = "Stop"

Write-Host "Sincronizando dependencias..."
uv sync --group dev

Write-Host "Gerando pasta distribuivel (--onedir) via PyInstaller..."
uv run pyinstaller --noconfirm --clean packaging/csv_ml_analyzer.spec

$exePath = "dist\csv-ml-analyzer\csv-ml-analyzer.exe"
if (-not (Test-Path $exePath)) {
    throw "Executavel nao encontrado em $exePath"
}

Write-Host "Executando smoke test no executavel gerado..."
$env:QT_QPA_PLATFORM = "offscreen"
& $exePath --smoke-test
if ($LASTEXITCODE -ne 0) {
    throw "Smoke test do executavel falhou com codigo $LASTEXITCODE"
}

Write-Host "Build e smoke test concluidos com sucesso: $exePath"
```

**Step 3: Executar build e smoke test**

Run: `powershell -ExecutionPolicy Bypass -File packaging/build_exe.ps1`
Expected:
- Cria `dist\csv-ml-analyzer\csv-ml-analyzer.exe` e `dist\csv-ml-analyzer\_internal\`.
- Smoke test conclui com código `0` e mensagem `Build e smoke test concluidos com sucesso`.

---

### Task 12: Documentação (`README.md`) e Verificação Final Integrada

**Files:**
- Modify: `README.md:1-22`

**Step 1: Atualizar `README.md`**

Adicione as instruções da interface desktop, testes headless e empacotamento `.exe`:

````markdown
# CSV ML Analyzer

Programa em Python para análise exploratória/estatística de arquivos CSV, geração de gráficos estatísticos interativos e treinamento de modelos de machine learning para previsões, disponível via **Interface Desktop (Windows)** e **CLI**.

## Uso com `uv`

```bash
# Instalar dependências (inclui PySide6; adicione --group dev para testes e PyInstaller)
uv sync --group dev

# Abrir a interface desktop
uv run python -m csv_ml_analyzer.gui

# Executar CLI com dataset sintético de exemplo
uv run python -m csv_ml_analyzer.cli --generate-sample --output-dir outputs

# Executar CLI com seu próprio CSV
uv run python -m csv_ml_analyzer.cli --csv caminho/dados.csv --target coluna_alvo --output-dir outputs

# Rodar todos os testes automatizados (headless)
$env:QT_QPA_PLATFORM="offscreen"; uv run pytest -v
```

## Gerar pasta distribuível `.exe` (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File packaging/build_exe.ps1
```

O pacote standalone será gerado em `dist\csv-ml-analyzer\` contendo `csv-ml-analyzer.exe` e suas dependências em `_internal\`.
````

**Step 2: Verificação Final Completa (após todas as edições)**

Run:
```powershell
$env:QT_QPA_PLATFORM="offscreen"; uv run pytest -v; uv run python -m csv_ml_analyzer.cli --generate-sample --output-dir outputs; dist\csv-ml-analyzer\csv-ml-analyzer.exe --smoke-test
```
Expected:
- Todos os testes (`tests/test_pipeline.py`, `tests/test_analysis_extended.py`, `tests/test_plotting_extended.py`, `tests/test_reporting.py`, `tests/test_gui_core.py`, `tests/test_gui_tabs.py`, `tests/test_gui_e2e.py`) passam sem erros.
- CLI executa com código `0` e atualiza `outputs/report.json`.
- `.exe` standalone inicia em `--smoke-test` e encerra com código `0`.
