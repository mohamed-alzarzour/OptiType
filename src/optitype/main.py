"""
Application Entry Point — OptiType v8.0
=======================================
- Imports PySide6 BEFORE OpenCV/MediaPipe for clean Qt 6 plugin loading
- Enforces single-instance guard via QLocalServer (never opens duplicate windows)
- Disables loky/joblib subprocess spawning inside frozen PyInstaller binaries
- Starts fullscreen by default so the 6 gaze zones align to screen edges
"""

from __future__ import annotations

import multiprocessing
import os
import sys

# Silence noisy MediaPipe/TensorFlow C++ logs & prevent loky subprocess spawning
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("JOBLIB_MULTIPROCESSING", "0")

# Ensure UTF-8 stdout/stderr on Windows consoles (prevents cp1252 crashes)
for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# CRITICAL: Import PySide6 BEFORE cv2 so PySide6's Qt 6 plugins always win
from PySide6.QtCore import Qt
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication

_INSTANCE_KEY = "OptiType_SingleInstance_v8"


def _try_notify_running_instance() -> bool:
    """If another OptiType process is already running, ask it to raise and return True."""
    sock = QLocalSocket()
    sock.connectToServer(_INSTANCE_KEY)
    if sock.waitForConnected(250):
        sock.write(b"RAISE")
        sock.flush()
        sock.waitForBytesWritten(250)
        sock.disconnectFromServer()
        return True
    return False


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("OptiType")
    app.setOrganizationName("OptiType")

    # Single-instance guard (never allow accidental second OptiType windows)
    if _try_notify_running_instance():
        return 0

    QLocalServer.removeServer(_INSTANCE_KEY)
    ipc_server = QLocalServer()
    ipc_server.listen(_INSTANCE_KEY)

    from optitype.ui.main_window import MainWindow

    window = MainWindow()

    def _on_second_instance() -> None:
        conn = ipc_server.nextPendingConnection()
        if conn is not None:
            conn.readAll()
            conn.close()
        if window.isMinimized():
            window.showFullScreen()
        window.raise_()
        window.activateWindow()

    ipc_server.newConnection.connect(_on_second_instance)

    # Fullscreen by default so TL/TM/TR and BL/BM/BR sit on the exact screen edges
    window.enter_fullscreen()
    code = app.exec()
    ipc_server.close()
    QLocalServer.removeServer(_INSTANCE_KEY)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
