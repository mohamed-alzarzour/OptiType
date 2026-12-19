"""
Training History View — OptiType v8.0
=====================================
Manages user calibration sessions with zero frame-loop disk I/O
and asynchronous QThread model retraining.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from optitype.config import AppConfig
from optitype.ml import trainer
from optitype.paths import get_sessions_dir
from optitype.ui.widgets import AsyncWorker


class HistoryView(QWidget):
    """Calibration session manager with Base vs Current accuracy comparison."""

    model_retrained = Signal()

    def __init__(self, config: AppConfig, parent: Any = None) -> None:
        super().__init__(parent)
        self._config = config
        self._worker: AsyncWorker | None = None
        self._history: dict[str, Any] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 8, 14, 6)
        root.setSpacing(14)

        # Header
        hdr = QHBoxLayout()
        col = QVBoxLayout()
        t = QLabel("Training History")
        t.setObjectName("PageTitle")
        s = QLabel("Toggle sessions active/excluded or remove noisy calibration data and retrain.")
        s.setObjectName("PageSubtitle")
        col.addWidget(t)
        col.addWidget(s)
        hdr.addLayout(col, 1)

        self.btn_retrain = QPushButton("Retrain All Models")
        self.btn_retrain.setObjectName("GradientBtn")
        self.btn_retrain.clicked.connect(self._retrain_async)
        hdr.addWidget(self.btn_retrain)
        root.addLayout(hdr)

        # Accuracy comparison card
        comp = QFrame()
        comp.setObjectName("GlassCard")
        cl = QVBoxLayout(comp)
        cl.setContentsMargins(16, 12, 16, 12)
        cl.setSpacing(8)

        r1 = QHBoxLayout()
        self.base_lbl = QLabel("Base Model: —")
        self.base_bar = QProgressBar()
        self.base_bar.setRange(0, 1000)
        self.base_bar.setFixedHeight(14)
        r1.addWidget(self.base_lbl, 0)
        r1.addWidget(self.base_bar, 1)

        r2 = QHBoxLayout()
        self.now_lbl = QLabel("Current Model: —")
        self.now_bar = QProgressBar()
        self.now_bar.setRange(0, 1000)
        self.now_bar.setFixedHeight(14)
        r2.addWidget(self.now_lbl, 0)
        r2.addWidget(self.now_bar, 1)

        cl.addLayout(r1)
        cl.addLayout(r2)
        root.addWidget(comp)

        # Table
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels([
            "#", "Date", "File", "Samples", "Quality", "Accuracy Impact", "Status"
        ])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        root.addWidget(self.table, 1)

        # Bottom action buttons
        act_row = QHBoxLayout()
        act_row.setSpacing(10)
        self.btn_toggle = QPushButton("Toggle Active / Exclude")
        self.btn_toggle.clicked.connect(self._toggle_selected)
        self.btn_delete = QPushButton("Delete Session Permanently")
        self.btn_delete.setObjectName("DangerBtn")
        self.btn_delete.clicked.connect(self._delete_selected)
        self.status_lbl = QLabel("")
        self.status_lbl.setObjectName("Muted")

        act_row.addWidget(self.btn_toggle)
        act_row.addWidget(self.btn_delete)
        act_row.addStretch(1)
        act_row.addWidget(self.status_lbl)
        root.addLayout(act_row)

    def refresh(self, model_data: dict[str, Any] | None = None) -> None:
        self._history = trainer.load_history()
        entries = self._history.get("entries", [])

        ba = float(self._history.get("base_accuracy", 0.0))
        bs = int(self._history.get("base_samples", 0))
        self.base_lbl.setText(f"Base Model ({bs:,} samples): {ba:.1%}")
        self.base_bar.setValue(int(round(ba * 1000)))
        self.base_bar.setFormat(f"{ba:.1%}")

        md = model_data or trainer.load_model(auto_rebuild=False)
        ca = float(md.get("accuracy", 0.0)) if md else 0.0
        cn = int(md.get("n_samples", 0)) if md else 0
        self.now_lbl.setText(f"Current Model ({cn:,} samples): {ca:.1%}")
        self.now_bar.setValue(int(round(ca * 1000)))
        self.now_bar.setFormat(f"{ca:.1%}")

        self.table.setRowCount(len(entries))
        for row, e in enumerate(entries):
            act = bool(e.get("active", True))
            date_raw = str(e.get("date", ""))
            try:
                date_str = datetime.fromisoformat(date_raw).strftime("%Y-%m-%d %H:%M")
            except ValueError:
                date_str = date_raw[:16]

            q = float(e.get("consistency_score", 0.0))
            ab = float(e.get("accuracy_before", 0.0))
            aa = float(e.get("accuracy_after", 0.0))
            delta = aa - ab
            impact_str = f"{ab:.1%} → {aa:.1%} ({delta:+.1%})" if (ab > 0 or aa > 0) else "Legacy (N/A)"

            vals = [
                str(e.get("id", row + 1)),
                date_str,
                str(e.get("session_file", "")),
                f"{int(e.get('samples_added', 0)):,}",
                f"{q:.0%}",
                impact_str,
                "Active" if act else "Excluded",
            ]
            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col == 6:
                    item.setForeground(QColor("#41cf6e" if act else "#f87171"))
                elif col == 4:
                    item.setForeground(
                        QColor("#41cf6e" if q >= 0.7 else ("#facc15" if q >= 0.5 else "#f87171"))
                    )
                self.table.setItem(row, col, item)

    def _selected_index(self) -> int:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else -1

    def _toggle_selected(self) -> None:
        idx = self._selected_index()
        entries = self._history.get("entries", [])
        if idx < 0 or idx >= len(entries):
            return
        entries[idx]["active"] = not entries[idx].get("active", True)
        trainer.save_history(self._history)
        self.refresh()
        self._retrain_async()

    def _delete_selected(self) -> None:
        idx = self._selected_index()
        entries = self._history.get("entries", [])
        if idx < 0 or idx >= len(entries):
            return
        e = entries[idx]
        ans = QMessageBox.question(
            self,
            "Delete Session",
            f"Permanently delete session #{e.get('id')} ({e.get('session_file')})?",
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        fp = get_sessions_dir() / str(e.get("session_file", ""))
        if fp.exists():
            fp.unlink()
        entries.pop(idx)
        trainer.save_history(self._history)
        self.refresh()
        self._retrain_async()

    def _retrain_async(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self.btn_retrain.setEnabled(False)
        self.btn_toggle.setEnabled(False)
        self.btn_delete.setEnabled(False)
        self.status_lbl.setText("Retraining all 5 ML models...")
        self._worker = AsyncWorker(
            trainer.retrain_current,
            prefer_head_pose=self._config.enable_head_pose,
        )
        self._worker.completed.connect(self._on_retrained)
        self._worker.failed.connect(self._on_retrain_failed)
        self._worker.start()

    def _on_retrained(self, res: Any) -> None:
        self.btn_retrain.setEnabled(True)
        self.btn_toggle.setEnabled(True)
        self.btn_delete.setEnabled(True)
        _, acc, n, name, _ = res
        self.status_lbl.setText(f"Updated: {name} · {acc:.1%} ({n:,} samples)")
        self.model_retrained.emit()
        self.refresh()

    def _on_retrain_failed(self, err: str) -> None:
        self.btn_retrain.setEnabled(True)
        self.btn_toggle.setEnabled(True)
        self.btn_delete.setEnabled(True)
        self.status_lbl.setText(f"Retrain failed: {err}")
