"""Tests for object-oriented Matplotlib Figure builders without pyplot dependency."""

from __future__ import annotations

import subprocess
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


def test_plotting_module_does_not_load_pyplot() -> None:
    code = (
        "import sys; "
        "import pandas as pd; "
        "from csv_ml_analyzer.plotting import build_histogram_figure, figure_to_png_bytes; "
        "df = pd.DataFrame({'x': [1.0, 2.0, 3.0, 4.0]}); "
        "fig = build_histogram_figure(df, 'x', show_kde=True); "
        "png = figure_to_png_bytes(fig); "
        "assert png[:8] == b'\\x89PNG\\r\\n\\x1a\\n'; "
        "assert 'matplotlib.pyplot' not in sys.modules, 'matplotlib.pyplot was imported!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed: {proc.stderr}"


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
        assert isinstance(fig, Figure)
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
