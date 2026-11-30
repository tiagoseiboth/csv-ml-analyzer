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
