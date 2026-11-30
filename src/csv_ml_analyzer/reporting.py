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
