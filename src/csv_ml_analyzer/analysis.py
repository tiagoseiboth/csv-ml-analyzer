"""CSV loading, cleaning, and descriptive/inferential statistical analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

CorrelationMethod = Literal["pearson", "spearman", "kendall"]
OutlierMethod = Literal["iqr", "zscore"]
TwoSampleTestType = Literal["ttest_welch", "mannwhitney"]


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


@dataclass(frozen=True)
class TargetCorrelation:
    """Pearson and Spearman correlation between a numeric feature and target."""

    feature: str
    pearson_r: float
    pearson_pvalue: float
    spearman_rho: float
    spearman_pvalue: float


@dataclass(frozen=True)
class DatasetSummary:
    """Complete statistical summary of a tabular dataset."""

    n_rows: int
    n_columns: int
    numeric_columns: list[str]
    categorical_columns: list[str]
    missing_by_column: dict[str, int]
    numeric_stats: list[NumericColumnStats]
    target_correlations: list[TargetCorrelation]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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


def analyze_dataframe(df: pd.DataFrame, target: str | None = None) -> DatasetSummary:
    """Compute descriptive statistics, dispersion, normality tests, and target correlations."""
    if target is not None and target not in df.columns:
        raise KeyError(f"Coluna alvo '{target}' nao encontrada. Colunas disponiveis: {list(df.columns)}")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [col for col in df.columns if col not in numeric_cols]
    missing_by_col = {col: int(df[col].isna().sum()) for col in df.columns}

    numeric_stats: list[NumericColumnStats] = []
    for col in numeric_cols:
        series = df[col].dropna().astype(float)
        values = series.to_numpy()
        if values.size == 0:
            continue

        q25, median, q75 = np.percentile(values, [25, 50, 75])
        mean_val = float(np.mean(values))
        std_val = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        var_val = float(np.var(values, ddof=1)) if values.size > 1 else 0.0
        min_val = float(np.min(values))
        max_val = float(np.max(values))
        data_range = max_val - min_val
        iqr_val = float(q75 - q25)
        cv_val: float | None = (
            (std_val / abs(mean_val)) if (values.size > 1 and not np.isclose(mean_val, 0.0)) else None
        )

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

    target_correlations: list[TargetCorrelation] = []
    if target is not None and target in numeric_cols:
        for col in numeric_cols:
            if col == target:
                continue
            pair = df[[col, target]].dropna()
            if len(pair) < 3:
                continue
            x = pair[col].to_numpy(dtype=float)
            y = pair[target].to_numpy(dtype=float)
            if float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
                continue
            p_r, p_pval = stats.pearsonr(x, y)
            s_rho, s_pval = stats.spearmanr(x, y)
            target_correlations.append(
                TargetCorrelation(
                    feature=col,
                    pearson_r=float(p_r),
                    pearson_pvalue=float(p_pval),
                    spearman_rho=float(s_rho),
                    spearman_pvalue=float(s_pval),
                )
            )
        target_correlations.sort(key=lambda item: abs(item.pearson_r), reverse=True)

    return DatasetSummary(
        n_rows=int(df.shape[0]),
        n_columns=int(df.shape[1]),
        numeric_columns=numeric_cols,
        categorical_columns=categorical_cols,
        missing_by_column=missing_by_col,
        numeric_stats=numeric_stats,
        target_correlations=target_correlations,
    )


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
        sub = df[[value_col, group_col]].dropna().copy()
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

    sub = df[[value_col, group_col]].dropna().copy()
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


def generate_sample_dataset(
    output_path: str | Path,
    n_samples: int = 300,
    seed: int = 42,
) -> Path:
    """Generate a realistic synthetic housing CSV with numeric, categorical, and missing values."""
    rng = np.random.default_rng(seed)
    area_m2 = rng.normal(loc=115.0, scale=35.0, size=n_samples).clip(35.0, 280.0)
    bedrooms = np.clip(np.round(area_m2 / 38.0 + rng.normal(0, 0.55, size=n_samples)), 1, 6).astype(int)
    age_years = rng.integers(0, 45, size=n_samples)
    distance_km = rng.gamma(shape=2.5, scale=3.2, size=n_samples).clip(0.5, 30.0)
    neighborhood = rng.choice(["Centro", "Jardins", "Vila Nova", "Parque Sul"], size=n_samples, p=[0.30, 0.25, 0.25, 0.20])

    neighborhood_premium = np.select(
        [neighborhood == "Jardins", neighborhood == "Centro", neighborhood == "Parque Sul"],
        [145_000.0, 95_000.0, 55_000.0],
        default=15_000.0,
    )

    price_brl = (
        120_000.0
        + 4_850.0 * area_m2
        + 32_000.0 * bedrooms
        - 2_400.0 * age_years
        - 6_500.0 * distance_km
        + neighborhood_premium
        + rng.normal(0.0, 28_000.0, size=n_samples)
    ).clip(150_000.0, None)

    df = pd.DataFrame(
        {
            "area_m2": np.round(area_m2, 1),
            "quartos": bedrooms,
            "idade_anos": age_years,
            "distancia_centro_km": np.round(distance_km, 2),
            "bairro": neighborhood,
            "preco_brl": np.round(price_brl, 2),
        }
    )

    # Inject a small fraction of realistic missing values in features (never in target)
    missing_area_idx = rng.choice(n_samples, size=max(1, n_samples // 30), replace=False)
    missing_bairro_idx = rng.choice(n_samples, size=max(1, n_samples // 40), replace=False)
    df.loc[missing_area_idx, "area_m2"] = np.nan
    df.loc[missing_bairro_idx, "bairro"] = np.nan

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
