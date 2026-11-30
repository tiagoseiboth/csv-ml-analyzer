"""Offline PDF rendering from self-contained HTML using QTextDocument + QPrinter."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QMarginsF
from PySide6.QtGui import QPageLayout, QPageSize, QTextDocument
from PySide6.QtPrintSupport import QPrinter


def export_html_to_pdf(html: str, output_path: str | Path) -> Path:
    """Render HTML into an A4 PDF file on the Qt GUI thread."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    printer = QPrinter(QPrinter.PrinterMode.HighResolution)
    printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
    printer.setOutputFileName(str(out))
    printer.setPageLayout(
        QPageLayout(
            QPageSize(QPageSize.PageSizeId.A4),
            QPageLayout.Orientation.Portrait,
            QMarginsF(12, 12, 12, 12),
            QPageLayout.Unit.Millimeter,
        )
    )

    doc = QTextDocument()
    doc.setHtml(html)
    print_fn = getattr(doc, "print_", None) or getattr(doc, "print")
    print_fn(printer)
    return out
