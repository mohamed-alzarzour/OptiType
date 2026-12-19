"""
Training Insights View — OptiType v8.0
======================================
Native embedded Matplotlib charts (FigureCanvasQTAgg) with instant tab
switching and one-click PDF report export via QFileDialog.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from optitype.ml import insights, trainer
from optitype.ui.widgets import AsyncWorker, GazeZoneCard


class InsightsView(QWidget):
    """Interactive analytics, PDF export, and hands-free bottom gaze navigation."""

    home_requested = Signal()

    def __init__(self, theme: str = "dark", parent: Any = None) -> None:
        super().__init__(parent)
        self._charts: list[tuple[str, Figure]] = []
        self._data: pd.DataFrame = pd.DataFrame()
        self._results: list[dict[str, Any]] = []
        self._worker: AsyncWorker | None = None
        self._gaze_cards: dict[str, GazeZoneCard] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 6, 12, 8)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        col = QVBoxLayout()
        t = QLabel("Training Insights & Analytics")
        t.setObjectName("PageTitle")
        self.sub_lbl = QLabel("Explore model accuracy, confusion matrix, gaze clusters, and feature discriminability.")
        self.sub_lbl.setObjectName("PageSubtitle")
        col.addWidget(t)
        col.addWidget(self.sub_lbl)
        hdr.addLayout(col, 1)

        self.btn_refresh = QPushButton("Refresh Charts")
        self.btn_refresh.clicked.connect(self.load_charts)
        self.btn_pdf = QPushButton("Export PDF Report")
        self.btn_pdf.setObjectName("GradientBtn")
        self.btn_pdf.clicked.connect(self._export_pdf)
        hdr.addWidget(self.btn_refresh)
        hdr.addWidget(self.btn_pdf)
        root.addLayout(hdr)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        # Hands-free bottom gaze dock (BL: Prev Chart | BM: Next Chart | BR: Home)
        gaze_row = QHBoxLayout()
        gaze_row.setSpacing(14)
        for z, title, accent in (
            ("BL", "← Prev Chart", "primary"),
            ("BM", "Next Chart →", "primary"),
            ("BR", "← Home", "success"),
        ):
            card = GazeZoneCard(z, theme=theme)
            card.setFixedHeight(60)
            card.set_content(title=title, accent=accent)
            card.clicked.connect(self.trigger_zone)
            self._gaze_cards[z] = card
            gaze_row.addWidget(card, 1)
        root.addLayout(gaze_row)

    def set_theme(self, theme: str) -> None:
        for c in self._gaze_cards.values():
            c.set_theme(theme)

    def on_gaze_update(self, zone: str | None, progress: float) -> None:
        for z, card in self._gaze_cards.items():
            card.set_gaze_state(z == zone, progress if z == zone else 0.0)

    def trigger_zone(self, zone: str) -> None:
        count = self.tabs.count()
        if zone == "BL" and count > 1:
            self.tabs.setCurrentIndex((self.tabs.currentIndex() - 1) % count)
        elif zone == "BM" and count > 1:
            self.tabs.setCurrentIndex((self.tabs.currentIndex() + 1) % count)
        elif zone == "BR":
            self.home_requested.emit()

    def load_charts(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self.btn_refresh.setEnabled(False)
        self.btn_pdf.setEnabled(False)
        self.sub_lbl.setText("Generating analytics charts from active dataset and trained models...")

        def _compute() -> tuple[pd.DataFrame, list[dict[str, Any]], list[tuple[str, Figure]]]:
            data = trainer.assemble_dataset()
            results = trainer.load_all_results()
            if not results and len(data) >= 30:
                results = trainer.train_all_models(data)
                if results:
                    trainer.save_all_models(results)
            charts = insights.generate_all_insights(data, results, test_split=0.20)
            return data, results, charts

        self._worker = AsyncWorker(_compute)
        self._worker.completed.connect(self._on_charts_ready)
        self._worker.failed.connect(self._on_charts_failed)
        self._worker.start()

    def _on_charts_ready(self, payload: Any) -> None:
        self._data, self._results, self._charts = payload
        self.tabs.clear()

        if not self._charts:
            empty = QLabel("No dataset available yet. Collect calibration data or build a model first.")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setObjectName("Muted")
            self.tabs.addTab(empty, "Overview")
        else:
            for title, fig in self._charts:
                canvas = FigureCanvasQTAgg(fig)
                holder = QWidget()
                hl = QVBoxLayout(holder)
                hl.setContentsMargins(10, 10, 10, 10)
                hl.addWidget(canvas)
                self.tabs.addTab(holder, title)

        best = self._results[0] if self._results else None
        if best:
            self.sub_lbl.setText(
                f"Best: {best['name']} ({best['accuracy']:.1%})  ·  "
                f"{len(self._data):,} samples  ·  {len(self._charts)} charts"
            )
        else:
            self.sub_lbl.setText(f"{len(self._data):,} samples loaded")

        self.btn_refresh.setEnabled(True)
        self.btn_pdf.setEnabled(bool(self._charts))

    def _on_charts_failed(self, err: str) -> None:
        self.sub_lbl.setText(f"Failed to generate insights: {err}")
        self.btn_refresh.setEnabled(True)
        self.btn_pdf.setEnabled(False)

    def _export_pdf(self) -> None:
        if not self._charts:
            return
        default_name = f"optitype_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Training Insights PDF",
            str(Path.home() / default_name),
            "PDF Files (*.pdf)",
        )
        if not out_path:
            return
        try:
            insights.export_pdf_report(self._charts, self._results, self._data, out_path)
            QMessageBox.information(self, "PDF Exported", f"Training report saved to:\n{out_path}")
        except Exception as exc:
            QMessageBox.warning(self, "Export Error", f"Could not save PDF:\n{exc}")
