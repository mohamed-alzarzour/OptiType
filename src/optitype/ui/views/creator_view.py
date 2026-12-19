"""
Multi-User Default Model Creator View — OptiType v8.0
=====================================================
Replaces the duplicated 2,293-line standalone creator.py script with a clean
integrated PySide6 workspace sharing the unified calibration and ML pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from optitype.config import CreatorConfig, load_creator_config, save_creator_config
from optitype.ml import creator_store
from optitype.ui.widgets import AsyncWorker


class CreatorView(QWidget):
    """Multi-participant data collection & default model builder."""

    collect_participant_requested = Signal(str, object, dict)  # name, save_dir(Path), creator_cfg_dict
    default_model_rebuilt = Signal()

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._cfg: CreatorConfig = load_creator_config()
        self._worker: AsyncWorker | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 8, 14, 6)
        root.setSpacing(14)

        hdr = QHBoxLayout()
        col = QVBoxLayout()
        t = QLabel("Default Dataset & Model Creator")
        t.setObjectName("PageTitle")
        s = QLabel("Collect multi-participant datasets, review quality per session, and build base models.")
        s.setObjectName("PageSubtitle")
        col.addWidget(t)
        col.addWidget(s)
        hdr.addLayout(col, 1)

        self.btn_collect = QPushButton("+ Collect Participant Session")
        self.btn_collect.setObjectName("GradientBtn")
        self.btn_collect.clicked.connect(self._start_collect)

        self.btn_build = QPushButton("Build Default Dataset && Train")
        self.btn_build.setObjectName("SuccessBtn")
        self.btn_build.clicked.connect(self._build_default_models)

        hdr.addWidget(self.btn_collect)
        hdr.addWidget(self.btn_build)
        root.addLayout(hdr)

        # Config strip (properly wires cv_folds & test_split!)
        cfg_card = QFrame()
        cfg_card.setObjectName("GlassCard")
        cl = QHBoxLayout(cfg_card)
        cl.setContentsMargins(14, 10, 14, 10)
        cl.setSpacing(14)

        self.sp_rounds = QSpinBox()
        self.sp_rounds.setRange(1, 10)
        self.sp_rounds.setValue(self._cfg.rounds)
        self.sp_sec = QSpinBox()
        self.sp_sec.setRange(3, 30)
        self.sp_sec.setValue(self._cfg.sec_per_visit)
        self.sp_split = QDoubleSpinBox()
        self.sp_split.setRange(0.10, 0.40)
        self.sp_split.setSingleStep(0.05)
        self.sp_split.setValue(self._cfg.test_split)
        self.sp_folds = QSpinBox()
        self.sp_folds.setRange(2, 10)
        self.sp_folds.setValue(self._cfg.cv_folds)

        for lbl, w in (
            ("Rounds:", self.sp_rounds),
            ("Sec/Visit:", self.sp_sec),
            ("Test Split:", self.sp_split),
            ("CV Folds:", self.sp_folds),
        ):
            cl.addWidget(QLabel(lbl))
            cl.addWidget(w)

        save_cfg_btn = QPushButton("Save Creator Settings")
        save_cfg_btn.clicked.connect(self._save_cfg)
        cl.addStretch(1)
        cl.addWidget(save_cfg_btn)
        root.addWidget(cfg_card)

        # Participant & Session Tree
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels([
            "Participant / Session", "Samples", "Quality", "Outliers", "Date", "Status"
        ])
        self.tree.setColumnWidth(0, 260)
        self.tree.setAlternatingRowColors(True)
        root.addWidget(self.tree, 1)

        # Bottom controls
        bot = QHBoxLayout()
        bot.setSpacing(10)
        self.btn_toggle = QPushButton("Toggle Accept / Reject")
        self.btn_toggle.clicked.connect(self._toggle_item)
        self.btn_reeval = QPushButton("Re-Evaluate Session")
        self.btn_reeval.clicked.connect(self._reevaluate_item)
        self.btn_del = QPushButton("Delete Selected")
        self.btn_del.setObjectName("DangerBtn")
        self.btn_del.clicked.connect(self._delete_item)
        self.summary_lbl = QLabel("")
        self.summary_lbl.setObjectName("Muted")

        bot.addWidget(self.btn_toggle)
        bot.addWidget(self.btn_reeval)
        bot.addWidget(self.btn_del)
        bot.addStretch(1)
        bot.addWidget(self.summary_lbl)
        root.addLayout(bot)

        self.refresh()

    def _save_cfg(self) -> None:
        self._cfg.rounds = self.sp_rounds.value()
        self._cfg.sec_per_visit = self.sp_sec.value()
        self._cfg.test_split = round(self.sp_split.value(), 2)
        self._cfg.cv_folds = self.sp_folds.value()
        save_creator_config(self._cfg)
        self.summary_lbl.setText("Creator settings saved.")

    def refresh(self) -> None:
        self.tree.clear()
        data = creator_store.load_users()
        users = data.get("users", [])
        total_acc_samples = 0
        total_acc_sessions = 0

        for ui, u in enumerate(users):
            sessions = u.get("sessions", [])
            u_samples = sum(int(s.get("samples", 0)) for s in sessions)
            acc_count = sum(1 for s in sessions if s.get("accepted", False))
            total_acc_sessions += acc_count
            total_acc_samples += sum(int(s.get("samples", 0)) for s in sessions if s.get("accepted", False))

            u_item = QTreeWidgetItem([
                f"{u.get('name', 'unknown')}  ({len(sessions)} sessions)",
                f"{u_samples:,}",
                "",
                "",
                "",
                f"{acc_count}/{len(sessions)} accepted",
            ])
            u_item.setData(0, Qt.ItemDataRole.UserRole, ("user", ui, -1))
            u_item.setForeground(5, QColor("#41cf6e" if acc_count > 0 else "#f87171"))

            for si, s in enumerate(sessions):
                acc = bool(s.get("accepted", False))
                cons = float(s.get("consistency", 0.0))
                outp = float(s.get("outlier_pct", 0.0))
                s_item = QTreeWidgetItem([
                    f"Session {si + 1} — {s.get('file', '')}",
                    f"{int(s.get('samples', 0)):,}",
                    f"{cons:.0%}",
                    f"{outp:.1f}%",
                    str(s.get("collected_at", ""))[:10],
                    "Accepted" if acc else "Rejected",
                ])
                s_item.setData(0, Qt.ItemDataRole.UserRole, ("session", ui, si))
                s_item.setForeground(5, QColor("#41cf6e" if acc else "#f87171"))
                u_item.addChild(s_item)

            self.tree.addTopLevelItem(u_item)
            u_item.setExpanded(True)

        self.summary_lbl.setText(
            f"{len(users)} participants  ·  {total_acc_sessions} accepted sessions  ·  {total_acc_samples:,} samples"
        )

    def _start_collect(self) -> None:
        users = creator_store.load_users().get("users", [])
        existing_names = [u.get("name", "") for u in users if u.get("name")]
        choices = ["+ New Participant"] + existing_names
        choice, ok = QInputDialog.getItem(
            self, "Select Participant", "Choose participant or create new:", choices, 0, False
        )
        if not ok:
            return
        if choice == "+ New Participant":
            name, ok2 = QInputDialog.getText(
                self, "New Participant ID", "Enter participant label (e.g. subject_07):"
            )
            if not ok2 or not name.strip():
                return
            participant = name.strip()
        else:
            participant = choice

        self._save_cfg()
        save_dir: Path = creator_store.user_dir(participant)
        self.collect_participant_requested.emit(participant, save_dir, self._cfg.to_dict())

    def on_session_collected(
        self, participant_name: str, filename: str, report: dict[str, Any], accepted: bool
    ) -> None:
        creator_store.add_session_record(participant_name, filename, report, accepted)
        self.refresh()

    def _selected_meta(self) -> tuple[str, int, int] | None:
        item = self.tree.currentItem()
        if item is None:
            return None
        return item.data(0, Qt.ItemDataRole.UserRole)

    def _toggle_item(self) -> None:
        meta = self._selected_meta()
        if not meta or meta[0] != "session":
            return
        creator_store.toggle_session_accepted(meta[1], meta[2])
        self.refresh()

    def _reevaluate_item(self) -> None:
        meta = self._selected_meta()
        if not meta or meta[0] != "session":
            return
        rep = creator_store.reevaluate_session(meta[1], meta[2])
        if rep:
            self.summary_lbl.setText(f"Re-evaluated: {rep['quality_score']:.0%} ({rep['recommendation']})")
        self.refresh()

    def _delete_item(self) -> None:
        meta = self._selected_meta()
        if not meta:
            return
        kind, ui, si = meta
        ans = QMessageBox.question(
            self, "Confirm Delete", f"Delete selected {kind} and its CSV data?"
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        if kind == "user":
            creator_store.delete_user(ui)
        else:
            creator_store.delete_session(ui, si)
        self.refresh()

    def _build_default_models(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._save_cfg()
        self.btn_build.setEnabled(False)
        self.summary_lbl.setText("Merging accepted sessions and training all 5 ML models...")
        self._worker = AsyncWorker(
            creator_store.build_default_dataset_and_models,
            test_split=self._cfg.test_split,
            cv_folds=self._cfg.cv_folds,
        )
        self._worker.completed.connect(self._on_build_done)
        self._worker.failed.connect(self._on_build_failed)
        self._worker.start()

    def _on_build_done(self, payload: Any) -> None:
        self.btn_build.setEnabled(True)
        cleaned, results = payload
        if not results:
            QMessageBox.warning(self, "No Accepted Data", "Accept at least one session with >=30 samples first.")
            self.refresh()
            return
        best = results[0]
        lines = [
            f"Default dataset built ({len(cleaned):,} clean samples).",
            f"Best Model: {best['name']} — {best['accuracy']:.2%} holdout / {best['cv_accuracy']:.2%} CV",
            "",
        ]
        for r in results:
            gcv = f"  |  Cross-Session: {r['group_cv_accuracy']:.1%}" if r.get("group_cv_accuracy") else ""
            lines.append(f"• {r['name']}: Holdout {r['holdout_accuracy']:.1%}  |  CV {r['cv_accuracy']:.1%}{gcv}")
        QMessageBox.information(self, "Default Model Created", "\n".join(lines))
        self.default_model_rebuilt.emit()
        self.refresh()

    def _on_build_failed(self, err: str) -> None:
        self.btn_build.setEnabled(True)
        QMessageBox.warning(self, "Build Error", f"Failed to build default models:\n{err}")
        self.refresh()
