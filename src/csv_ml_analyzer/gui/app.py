"""Desktop application launcher with --smoke-test support for packaged executable checks."""

from __future__ import annotations

import argparse
import sys

from PySide6.QtWidgets import QApplication

from .main_window import MainWindow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="csv-ml-analyzer-gui", add_help=True)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Inicializa a janela principal para verificacao automatizada e encerra imediatamente.",
    )
    args = parser.parse_args(argv)

    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication(sys.argv[:1])
    app.setApplicationName("CSV ML Analyzer")
    app.setStyle("Fusion")

    window = MainWindow()
    if args.smoke_test:
        assert window.tabs.count() == 4
        window.close()
        return 0

    window.show()
    return int(app.exec()) if owns_app else 0


if __name__ == "__main__":
    raise SystemExit(main())
