"""Main desktop window coordinating CSV loading, tabs, background workers, and HTML/PDF/JSON exports."""

from __future__ import annotations

import tempfile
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

    def _resolve_sample_path(self) -> Path:
        preferred = Path("data/sample_housing.csv")
        try:
            preferred.parent.mkdir(parents=True, exist_ok=True)
            probe = preferred.parent / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return preferred
        except OSError:
            return Path(tempfile.gettempdir()) / "csv_ml_analyzer_sample_housing.csv"

    def _generate_and_load_sample(self, target_path: Path) -> pd.DataFrame:
        generate_sample_dataset(target_path)
        return load_csv(target_path)

    def _on_generate_sample_clicked(self) -> None:
        target_path = self._resolve_sample_path()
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
        if suffix == ".json" or ("JSON" in selected_filter and suffix == ""):
            fmt = "json"
            if suffix == "":
                path = path.with_suffix(".json")
        elif suffix == ".html" or ("HTML" in selected_filter and suffix == ""):
            fmt = "html"
            if suffix == "":
                path = path.with_suffix(".html")
        else:
            fmt = "pdf"
            if suffix == "":
                path = path.with_suffix(".pdf")

        try:
            if fmt == "pdf":
                # Build HTML payload and print via QTextDocument/QPrinter strictly on the Qt GUI thread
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
