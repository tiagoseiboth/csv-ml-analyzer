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
