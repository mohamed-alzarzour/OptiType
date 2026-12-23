"""
About View — OptiType v8.0
==========================
Glassmorphic credits view with clickable personal portfolio (moha5o.me),
academic references, and zero exposed student numbers.
"""

from __future__ import annotations

import webbrowser
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from optitype import __version__
from optitype.paths import get_asset_path


class AboutView(QWidget):
    """Project overview and developer credits."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 16, 24, 16)
        root.setAlignment(Qt.AlignmentFlag.AlignCenter)

        card = QFrame()
        card.setObjectName("HeroCard")
        card.setMaximumWidth(700)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(34, 28, 34, 28)
        cl.setSpacing(14)

        logo_lbl = QLabel()
        logo_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lp = get_asset_path("logo-256.png")
        if lp.exists():
            pm = QPixmap(str(lp)).scaled(
                84, 84, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            logo_lbl.setPixmap(pm)
        cl.addWidget(logo_lbl)

        self.title_lbl = QLabel()
        self.title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cl.addWidget(self.title_lbl)
        self.set_theme("dark")

        desc = QLabel(
            "A free, 100% offline assistive technology system enabling hands-free typing using "
            "only a standard webcam. Powered by PySide6 (Qt 6), MediaPipe 478-point tracking, "
            "3D head-pose features, blink filtering, offline EN/TR word prediction, and a "
            "translucent Desktop Overlay. © 2026 Mohamed Alzarzour — All Rights Reserved."
        )
        desc.setWordWrap(True)
        desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        desc.setObjectName("Muted")
        cl.addWidget(desc)

        info = QFrame()
        info.setObjectName("SubCard")
        il = QVBoxLayout(info)
        il.setContentsMargins(20, 16, 20, 16)
        il.setSpacing(8)

        link_rows = [
            ("Developer", "Mohamed Alzarzour ↗", "https://moha5o.me"),
            ("Supervisor", "Dr. Öğr. Üyesi Ammar Mohammed Ali Al-Qadasi ↗", "https://unis.karabuk.edu.tr/akademisyen/ammarmohammed"),
            ("Department", "Computer Engineering ↗", "https://bbf.karabuk.edu.tr/bilgisayar"),
            ("University", "Karabük University ↗", "https://www.karabuk.edu.tr"),
        ]
        for k, label, url in link_rows:
            r = QHBoxLayout()
            kl = QLabel(k.upper())
            kl.setFixedWidth(110)
            kl.setStyleSheet("font-size: 10.5px; font-weight: 800; letter-spacing: 1px; color: #5d688a;")
            vl = QLabel(f"<a href='{url}' style='color:#22d3ee; text-decoration:none; font-weight:700'>{label}</a>")
            vl.setOpenExternalLinks(True)
            r.addWidget(kl)
            r.addWidget(vl, 1)
            il.addLayout(r)

        cl.addWidget(info)

        links_row = QHBoxLayout()
        links_row.setSpacing(10)
        links = [
            ("Portfolio (moha5o.me)", "https://moha5o.me", "GradientBtn"),
            ("OptiType Web", "https://optitype.moha5o.me", "PrimaryBtn"),
            ("GitHub", "https://github.com/mohamed-alzarzour/OptiType", ""),
            ("LinkedIn", "https://www.linkedin.com/in/mohamed-alzarzour/", ""),
        ]
        for lbl, url, obj_name in links:
            btn = QPushButton(lbl)
            if obj_name:
                btn.setObjectName(obj_name)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, u=url: webbrowser.open(u))
            links_row.addWidget(btn)
        cl.addLayout(links_row)

        root.addWidget(card)

    def set_theme(self, theme: str) -> None:
        opti_col = "#111827" if theme == "light" else "#eef2ff"
        blue_col = "#0e86d4" if theme == "light" else "#18a0f8"
        green_col = "#16a34a" if theme == "light" else "#41cf6e"
        self.title_lbl.setText(
            f"<span style='font-size:28px;font-weight:900;color:{opti_col}'>Opti</span>"
            f"<span style='font-size:28px;font-weight:900;color:{blue_col}'>Type</span>"
            f"<span style='font-size:15px;font-weight:700;color:{green_col}'>  v{__version__}</span>"
        )
