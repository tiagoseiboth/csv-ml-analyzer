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
