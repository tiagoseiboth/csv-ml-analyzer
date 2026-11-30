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
