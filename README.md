<div align="center">
  <img src="assets/logo-256.png" alt="OptiType Logo" width="136" />
  <h1>OptiType v8.0 — Eye-Based Typing System</h1>
  <p><strong>A free, 100% offline, ML-powered hands-free typing application &amp; translucent desktop overlay built with PySide6 (Qt 6), MediaPipe, and scikit-learn.</strong></p>

  <p>
    <a href="https://optitype.moha5o.me"><img src="https://img.shields.io/badge/Website-optitype.moha5o.me-18a0f8?style=for-the-badge" alt="Website" /></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/UI-PySide6_(Qt_6)-41cd52?style=for-the-badge&logo=qt&logoColor=white" alt="PySide6" />
    <img src="https://img.shields.io/badge/Vision-MediaPipe-ff6f00?style=for-the-badge&logo=google&logoColor=white" alt="MediaPipe" />
    <img src="https://img.shields.io/badge/ML-scikit--learn-f7931e?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn" />
    <img src="https://img.shields.io/badge/Target-Debian_%2F_Ubuntu_%26_Windows-d70a53?style=for-the-badge&logo=debian&logoColor=white" alt="Platforms" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-41cf6e?style=for-the-badge" alt="MIT License" /></a>
  </p>
</div>

---

## Overview

Commercial eye-tracking assistive hardware typically costs **$5,000–$15,000** and requires specialized infrared sensors. **OptiType** delivers real-time gaze-based typing using **only a standard webcam** — completely offline and open source.

Version **8.0** rebuilds the entire desktop experience on **PySide6 (Qt 6)** with non-blocking `QThread` camera tracking, MediaPipe `VIDEO`-mode 478-point face/iris landmarking, 3D head-pose compensation, blink-tolerant dwell holding, offline **English & Turkish** word prediction, and a **translucent always-on-top Desktop Overlay** that types directly into browsers, editors, and chat apps.

---

## Interface Preview

| Dashboard & Live Gaze Nav | 6-Zone Typing Workspace & Word Prediction |
| :---: | :---: |
| ![OptiType Dashboard](assets/screenshots/main_menu.png) | ![OptiType Typing Workspace](assets/screenshots/typing_interface.png) |

| Native Training Insights | High-Contrast Confusion Matrix |
| :---: | :---: |
| ![Training Insights](assets/screenshots/insights.png) | ![Confusion Matrix](assets/screenshots/confusion_matrix.png) |

---

## Key Capabilities

- **Edge-Locked Fullscreen Spatial Shell & Dynamic Header:** Launches fullscreen by default so all 6 gaze targets (`TL/TM/TR`, `BL/BM/BR`) sit flush on the screen edges. In **Eye Mode (`Eyes On`)**, the header and typing capsule dock cleanly in the middle band; switch to **Mouse Mode (`Eyes Off`)** or open **Insights / Settings / Lab Tools** and the header smoothly docks at the top.
- **5-Second Eyes-Closed Pause / Resume:** Close both eyes for 5 seconds anywhere in the app (or Desktop Overlay) to hands-free toggle between **Eye Mode** and **Mouse / Rest Mode** with a live floating progress ring.
- **3-Stage Interactive Startup Experience:** Opens with a 60 FPS biometric iris intro, a 4-page animated **Setup & Eye-Movement Guide** (lighting comparison, realistic eye movement, dwell typing, and 5s pause — with *"Do not show again"* toggle in Settings), and a `5 → 0` **"Start Typing"** countdown.
- **Translucent Desktop Overlay & OS-Wide Typing:** Launch a frameless, non-focus-stealing overlay over your desktop to type directly into Chrome, editors, terminals, or chat apps (`wtype`/`ydotool`/`xdotool` on Linux, native Win32 `SendInput` on Windows, plus clipboard sync).
- **Complete 6-Zone Gaze Keyboard:** Full hands-free access to letters, **Shift / Caps Lock**, **Numbers (`0–9`)**, **Symbols**, **Enter / Backspace / Undo / Copy / Clear**, and **live Word Predictions** in both **English** (Frequency & Alphabetical) and **Turkish** (`Ç, Ğ, İ, Ö, Ş, Ü`).
- **100% Hands-Free Gaze Navigation:** Navigate Home, Typing, Desktop Overlay, Quick Calibration, Insights, and Quick Settings using only your eyes — alongside full mouse and keyboard support.
- **Upgraded CV & ML Pipeline:**
  - MediaPipe `FaceLandmarker` in `RunningMode.VIDEO` with `model_asset_buffer` (Unicode-path safe) and 3D facial transformation matrix output.
  - **11 Features:** 8 normalized eye-gaze ratios (`pupil_x`, `vert_ratio`, `EAR`, `iris_y_rel` × 2 eyes) + 3 head-pose angles (`head_yaw`, `head_pitch`, `head_roll`), backward-compatible with legacy 8-feature datasets.
  - **Blink-Tolerant Dwell:** Natural eye blinks (EAR below threshold) briefly freeze dwell progress instead of resetting it.
- **Quick 12s Calibration & Quality Gate:** Rapid startup adaptation plus full multi-round **Improve Accuracy** sessions with automated Fisher separation, tightness, balance, outlier detection, and real **before → after** accuracy impact scoring.
- **Native Analytics & Multi-User Dataset Creator:** 7 embedded Matplotlib charts (`FigureCanvasQTAgg`), 1-click multi-page PDF export, and an integrated multi-participant dataset builder.
- **100% Offline & Private:** Zero cloud APIs or telemetry; all camera frames and models stay strictly on your machine.

---

## Architecture

```mermaid
flowchart LR
    Cam["Webcam QThread\n(core/camera.py)"] --> MP["MediaPipe FaceLandmarker\nVIDEO Mode + 3D Pose\n(core/tracker.py)"]
    MP --> FE["FeatureExtractor\n8 Gaze + 3 Pose + EAR Blink\n(core/features.py)"]
    FE --> GC["GazeController\n5-Model Classifier + Smoothing\n+ Blink-Tolerant Dwell"]
    GC --> TE["TypingEngine + WordPredictor\nEN/TR Layouts + Autocomplete"]
    TE --> UI["PySide6 TypingView &\nTranslucent DesktopOverlayWindow"]
    TE --> OS["KeystrokeInjector\nwtype / xdotool / Win32 SendInput"]
    FE --> CAL["CalibrationView &\nCreatorView"]
    CAL --> EV["SessionEvaluator\nFisher + Real Accuracy Delta"]
    EV --> TR["ModelTrainer (5 Classifiers)\nHoldout + Stratified + Cross-Session CV"]
    TR --> INS["InsightsView\n7 Matplotlib Charts + PDF"]
```

```text
eye_typing_app/
├── app.py                        # Thin application launcher
├── pyproject.toml                # Packaging, pytest, and ruff config
├── requirements.txt              # Direct Python dependencies
├── src/optitype/
│   ├── paths.py                  # Frozen-aware APP_DIR & USER_DATA_DIR
│   ├── config.py                 # Typed AppConfig & CreatorConfig
│   ├── core/                     # camera, tracker, features, keyboard_layout, predictor, keystroke_injector
│   ├── ml/                       # trainer, evaluator, insights, creator_store
│   └── ui/                       # theme, gaze_controller, widgets, main_window, overlay_window, views/*
├── tests/                        # Automated pytest suite (core, ML, headless Qt UI)
├── packaging/                    # Tracked PyInstaller spec, Debian .deb/.AppImage & Windows scripts
└── .github/workflows/            # Automated CI (pytest) & Debian Release workflows
```

---

## Model Benchmarks (Honest Evaluation)

Trained and evaluated on **4,068 clean gaze samples** across 6 anonymized participants (`subject_01`–`subject_06`) using **Holdout (20%)**, **5-Fold Stratified CV**, and **Cross-Session GroupKFold CV** (testing on completely unseen sessions to prevent consecutive-frame leakage):

| Algorithm | Holdout (20%) | 5-Fold Stratified CV | Cross-Session CV (Unseen Session) |
| :--- | :---: | :---: | :---: |
| **Neural Network (MLP)** | **97.05%** | 96.53% | 73.79% |
| **SVM (RBF)** | **97.05%** | **96.68%** | 71.87% |
| **K-Nearest Neighbors (KNN)** | 96.31% | 96.37% | **77.27%** |
| **Gradient Boosting (GB)** | 95.70% | 94.65% | 75.54% |
| **Random Forest (RF)** | 95.45% | 94.78% | 75.77% |

> **Why report Cross-Session CV alongside Holdout?** Random frame splits achieve ~97%, while completely unseen sessions start around ~74–77% due to unique eye geometry, seating distance, and camera angle. Running OptiType's **12-second Quick Calibration** adapts the classifier to your session and rapidly bridges that gap.

---

## Getting Started

### Option 1: Install on Debian / Ubuntu Linux (`.deb` / `.AppImage` / `.tar.gz`)

Download the latest Linux package from **[GitHub Releases](https://github.com/mohamed-alzarzour/OptiType/releases)** or **[optitype.moha5o.me](https://optitype.moha5o.me)**:

```bash
sudo apt install ./optitype_8.0.0_amd64.deb
optitype
```

*(Optional for OS-wide typing into external apps: `sudo apt install xdotool wtype`)*

Portable Linux formats are also available: `OptiType-8.0.0-x86_64.AppImage` and `OptiType_8.0.0_linux_x86_64.tar.gz`.

### Option 2: Install on Windows 10 / 11 (`.exe` Installer or Portable `.zip`)

Download from **[GitHub Releases](https://github.com/mohamed-alzarzour/OptiType/releases)** or **[optitype.moha5o.me](https://optitype.moha5o.me)** — **no Python installation required**:

- **Modern Dark Installer:** Run `OptiType_Setup_8.0.0.exe` (includes desktop/Start Menu shortcuts and matching dark uninstaller).
- **Portable Edition:** Extract `OptiType_8.0.0_windows_x64.zip` anywhere and launch `OptiType\OptiType.exe`.

### Option 3: Run from Source (Linux & Windows)

**Prerequisites:** Python 3.10–3.12 (64-bit Python 3.12 recommended on Windows for MediaPipe), standard webcam.

```bash
git clone https://github.com/mohamed-alzarzour/OptiType.git
cd OptiType

python3 -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows:
# .venv\Scripts\activate

pip install -r requirements.txt
python app.py
```

---

## Testing & Building Packages

### Run Automated Test Suite
```bash
pip install pytest
QT_QPA_PLATFORM=offscreen pytest -v
```

### Build Debian `.deb`, Portable `.tar.gz`, and `.AppImage`
```bash
chmod +x packaging/build_debian.sh
./packaging/build_debian.sh
# Outputs written to packaging/out/
```

### Build on Windows 10 / 11 (`.exe` Installer + Portable `.zip`)
Install **Python 3.12 (64-bit)** and **Inno Setup 6**, then run:
```cmd
packaging\build_windows.bat
```
This automatically builds both `OptiType_8.0.0_windows_x64.zip` (portable) and `OptiType_Setup_8.0.0.exe` (modern dark installer via [installer.iss](installer.iss)) in `packaging\out\`.

---

## Linked Website & Author

- **Official Website & Docs:** **[optitype.moha5o.me](https://optitype.moha5o.me)** ([OptiType-Website Repo](https://github.com/mohamed-alzarzour/OptiType-Website))
- **Developer:** **[Mohamed Alzarzour](https://moha5o.me)** — Computer Engineering, Karabük University
  - [Portfolio](https://moha5o.me) · [GitHub](https://github.com/mohamed-alzarzour) · [LinkedIn](https://www.linkedin.com/in/mohamed-alzarzour/) · [Instagram](https://www.instagram.com/moha5o/)
- **Academic Supervisor:** Dr. Öğr. Üyesi Ammar Mohammed Ali Al-Qadasi

## License

Licensed under the **MIT License** — see [LICENSE](LICENSE).
