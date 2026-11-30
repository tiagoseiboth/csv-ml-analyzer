"""Module entrypoint for `python -m csv_ml_analyzer.gui` and PyInstaller."""

from csv_ml_analyzer.gui.app import main

if __name__ == "__main__":
    raise SystemExit(main())
