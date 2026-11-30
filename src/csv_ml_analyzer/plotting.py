"""Statistical and ML diagnostic visualizations using Matplotlib's pure OO Figure API."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, Literal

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


def _plot_hist_on_ax(ax: Any, values: np.ndarray, col: str, show_kde: bool = True) -> None:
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
        sub = df[[value_col, group_col]].dropna().copy()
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
    sub = df[cols].dropna(subset=[x_col, y_col]).copy()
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
    """Build bar chart for top-N categorical frequencies."""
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
