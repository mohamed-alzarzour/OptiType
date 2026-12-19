#!/usr/bin/env python3
"""
OptiType v8.0 — Thin Root Launcher
==================================
Usage: python app.py
"""

from __future__ import annotations

import multiprocessing
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

if __name__ == "__main__":
    # CRITICAL for PyInstaller (.deb / .AppImage / .exe): prevents child workers
    # from re-launching a second OptiType GUI window on Linux & Windows.
    multiprocessing.freeze_support()
    from optitype.main import main

    raise SystemExit(main())
