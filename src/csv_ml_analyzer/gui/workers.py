"""Background QRunnable workers for non-blocking CSV, statistics, and ML execution."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QRunnable, Signal


class WorkerSignals(QObject):
    """Qt signals emitted by background QRunnable tasks."""

    finished = Signal(object)
    error = Signal(str)
    done = Signal()


class FunctionWorker(QRunnable):
    """Execute a pure Python callable on QThreadPool and forward result or error."""

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self.signals = WorkerSignals()

    def run(self) -> None:
        try:
            result = self._fn(*self._args, **self._kwargs)
            self.signals.finished.emit(result)
        except Exception as exc:  # noqa: BLE001 - forwarded cleanly to UI dialog
            self.signals.error.emit(str(exc))
        finally:
            self.signals.done.emit()
