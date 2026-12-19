# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller Spec — OptiType v8.0 (PySide6 + MediaPipe)
======================================================
Build from eye_typing_app/:
    pyinstaller --clean packaging/build.spec
"""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).resolve().parent
block_cipher = None

mp_datas = collect_data_files("mediapipe")
mp_bins = collect_dynamic_libs("mediapipe")

bundled_datas = mp_datas + [
    (str(ROOT / "assets"), "assets"),
    (str(ROOT / "face_landmarker.task"), "."),
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "config.json"), "."),
    (str(ROOT / "data" / "default_dataset.csv"), "data"),
    (str(ROOT / "models"), "models"),
    (str(ROOT / "default_model_creator" / "creator_config.json"), "default_model_creator"),
    (str(ROOT / "default_model_creator" / "users.json"), "default_model_creator"),
]

a = Analysis(
    [str(ROOT / "app.py")],
    pathex=[str(ROOT / "src")],
    binaries=mp_bins,
    datas=bundled_datas,
    hiddenimports=[
        "PySide6.QtNetwork",
        "sklearn.utils._typedefs",
        "sklearn.neighbors._partition_nodes",
        "sklearn.utils._heap",
        "sklearn.utils._sorting",
        "sklearn.utils._vector_sentinel",
        "sklearn.tree._utils",
        "sklearn.neural_network._multilayer_perceptron",
        "sklearn.svm",
        "sklearn.ensemble",
        "sklearn.neighbors",
        "scipy.special._cdflib",
        "mediapipe.tasks",
        "mediapipe.tasks.python",
        "mediapipe.tasks.python.core",
        "mediapipe.tasks.python.core.base_options",
        "mediapipe.tasks.python.vision",
        "mediapipe.tasks.python.vision.face_landmarker",
        "matplotlib.backends.backend_qtagg",
        "matplotlib.backends.backend_agg",
        "matplotlib.backends.backend_pdf",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["PySide6.QtWebEngine", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtPdf", "tkinter"],
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="OptiType",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=str(ROOT / "assets" / "logo.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="OptiType",
)
