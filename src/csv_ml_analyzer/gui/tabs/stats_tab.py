"""Configurable statistical analyses tab (descriptive, categorical, outliers, correlation, regression, tests)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, Signal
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
        self.combo_hyp_type.currentIndexChanged.connect(self._sync_hyp_defaults)
        self.btn_run.clicked.connect(self.run_requested.emit)
        self.btn_export_csv.clicked.connect(self._export_current_table)

    def _sync_outlier_default(self) -> None:
        method = self.combo_outlier_method.currentData()
        self.spin_outlier_thresh.setValue(1.5 if method == "iqr" else 3.0)

    def _sync_hyp_defaults(self) -> None:
        df = self._state.df
        if df is None:
            return
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = [c for c in df.columns if c not in num_cols]
        htype = str(self.combo_hyp_type.currentData())

        if htype == "chi_square" and len(cat_cols) >= 2:
            self.combo_hyp_col1.setCurrentText(cat_cols[0])
            self.combo_hyp_col2.setCurrentText(cat_cols[1])
        elif htype in ("ttest_welch", "mannwhitney", "anova"):
            if num_cols:
                self.combo_hyp_col1.setCurrentText(num_cols[0])
            if cat_cols:
                self.combo_hyp_col2.setCurrentText(cat_cols[0])
            elif len(num_cols) >= 2:
                self.combo_hyp_col2.setCurrentText(num_cols[1])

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
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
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
        self._sync_hyp_defaults()
        self.btn_run.setEnabled(True)

    def selected_numeric_columns(self) -> list[str]:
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
