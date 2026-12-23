<div align="center">
  <a href="https://optitype.moha5o.me">
    <img src="assets/logo-256.png" alt="OptiType Logo" width="76" height="76" />
  </a>

  <h1>OptiType</h1>

  <p>
    <strong>ML-powered hands-free eye-tracking typing system, spatial 6-zone gaze keyboard, and translucent desktop overlay.</strong>
  </p>

  <p>
    <a href="https://optitype.moha5o.me">
      <img src="https://img.shields.io/badge/Live_Website-optitype.moha5o.me-18A0F8?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Live Website" />
    </a>
    <a href="https://github.com/mohamed-alzarzour/OptiType/releases/tag/v8.0.0">
      <img src="https://img.shields.io/badge/Download-v8.0.0_(Linux_%26_Windows)-41CF6E?style=for-the-badge&logo=github&logoColor=05070E" alt="Download v8.0.0" />
    </a>
    <a href="https://www.moha5o.me">
      <img src="https://img.shields.io/badge/Portfolio-moha5o.me-18181B?style=for-the-badge&logo=aboutdotme&logoColor=white" alt="Portfolio" />
    </a>
  </p>

  <br />

  <a href="https://optitype.moha5o.me">
    <img src="assets/github-social-preview.png" alt="OptiType v8.0 Banner" width="100%" />
  </a>
</div>

<br />

## About the Project

Commercial eye-tracking assistive hardware typically costs **$5,000–$15,000** and depends on specialized infrared sensors, leaving hands-free communication out of reach for most people with motor disabilities. **OptiType** brings real-time gaze-based typing to **any standard webcam** — completely offline and free to use.

Version **8.0** rebuilds the entire desktop experience on **PySide6 (Qt 6)** with an edge-locked fullscreen spatial shell, non-blocking `QThread` camera streaming, MediaPipe `VIDEO`-mode 478-point face and iris tracking, 3D head-pose compensation, blink-tolerant dwell holding, a **5-second eyes-closed pause/resume gesture**, offline **English & Turkish** word prediction, and a **translucent always-on-top Desktop Overlay** that types directly into browsers, editors, terminals, and chat apps.

---

## Download & Installation

The compiled **OptiType v8.0.0** desktop application is **free to download and use** on **Linux** and **Windows** — no Python installation or technical setup required.

Download your platform package from **[optitype.moha5o.me/en/download](https://optitype.moha5o.me/en/download)** or **[GitHub Releases (v8.0.0)](https://github.com/mohamed-alzarzour/OptiType/releases/tag/v8.0.0)**:

| Platform | Package | Format | Notes |
| :--- | :--- | :--- | :--- |
| **Debian / Ubuntu Linux** | [`optitype_8.0.0_amd64.deb`](https://github.com/mohamed-alzarzour/OptiType/releases/download/v8.0.0/optitype_8.0.0_amd64.deb) | `.deb` Installer | **Recommended** — adds menu icon & `optitype` command |
| **Any Linux Distro** | [`OptiType-8.0.0-x86_64.AppImage`](https://github.com/mohamed-alzarzour/OptiType/releases/download/v8.0.0/OptiType-8.0.0-x86_64.AppImage) | `.AppImage` | Portable single-file executable, no install required |
| **Linux Archive** | [`OptiType_8.0.0_linux_x86_64.tar.gz`](https://github.com/mohamed-alzarzour/OptiType/releases/download/v8.0.0/OptiType_8.0.0_linux_x86_64.tar.gz) | `.tar.gz` | Portable extracted folder |
| **Windows 10 / 11 (x64)** | [`OptiType_Setup_8.0.0.exe`](https://github.com/mohamed-alzarzour/OptiType/releases/download/v8.0.0/OptiType_Setup_8.0.0.exe) | `.exe` Installer | **Recommended** — modern dark 2-click setup & uninstaller |
| **Windows 10 / 11 Portable** | [`OptiType_8.0.0_windows_x64.zip`](https://github.com/mohamed-alzarzour/OptiType/releases/download/v8.0.0/OptiType_8.0.0_windows_x64.zip) | `.zip` Archive | Extract anywhere and run `OptiType\OptiType.exe` |

### Installing on Linux

**Debian / Ubuntu (`.deb` — Recommended):**
```bash
sudo apt install ./optitype_8.0.0_amd64.deb
optitype
```
*(Optional — to enable OS-wide typing into external apps via Desktop Overlay, install `xdotool` on X11/XWayland or `wtype` on Wayland: `sudo apt install xdotool wtype`.)*

**Universal Portable (`.AppImage`):**
```bash
chmod +x OptiType-8.0.0-x86_64.AppImage
./OptiType-8.0.0-x86_64.AppImage
```

**Portable Archive (`.tar.gz`):**
```bash
tar -xzf OptiType_8.0.0_linux_x86_64.tar.gz
./OptiType/OptiType
```

### Installing on Windows 10 / 11

- **Installer (`.exe` — Recommended):** Run `OptiType_Setup_8.0.0.exe`, pick your install folder, and click **Install OptiType**. Includes Start Menu & Desktop shortcuts and a matching uninstaller (`unins000.exe` / Windows Settings → Apps).
- **Portable (`.zip`):** Right-click `OptiType_8.0.0_windows_x64.zip` → **Extract All**, then double-click `OptiType\OptiType.exe`. Native Win32 `SendInput` OS-wide typing works out of the box with zero extra dependencies.

---

## Interface Gallery

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/screenshots/main_menu.png" alt="Spatial Home Dashboard" />
      <br />
      <sub><strong>Spatial Home Dashboard</strong> — Edge-locked 6-zone hands-free gaze navigation with middle-docked control bar</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/screenshots/typing_interface.png" alt="6-Zone Typing Workspace" />
      <br />
      <sub><strong>6-Zone Typing Workspace</strong> — Rising liquid dwell gradients, live EN/TR word predictions &amp; compact eye lens</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/screenshots/insights.png" alt="Training Insights & Analytics" />
      <br />
      <sub><strong>Training Insights &amp; Analytics</strong> — 7 embedded Matplotlib charts comparing all 5 classifiers with 1-click PDF export</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/screenshots/confusion_matrix.png" alt="High-Contrast Confusion Matrix" />
      <br />
      <sub><strong>Per-Zone Confusion Matrix</strong> — Real-time misclassification diagnostics across all 6 spatial gaze regions</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="assets/screenshots/settings.png" alt="Settings & Model Management" width="100%" />
  <br />
  <sub><strong>Settings &amp; Model Studio</strong> — Hot-swap between 5 ML classifiers, tune dwell/smoothing/blink thresholds, and switch Dark/Light themes</sub>
</p>

---

## Key Capabilities

- **Edge-Locked Spatial Shell & Dynamic Header** — Launches fullscreen so all 6 gaze zones (`TL/TM/TR`, `BL/BM/BR`) sit flush on the screen edges for maximum vertical gaze separation. In **Eye Mode (`Eyes On`)**, the header and typing capsule dock cleanly in the middle band; in **Mouse Mode (`Eyes Off`)** or inside **Insights / Settings / Lab Tools**, the header smoothly docks at the top.
- **5-Second Eyes-Closed Pause & Resume** — Close both eyes for 5 seconds on any screen (including Desktop Overlay) to hands-free toggle between **Eye Mode** and **Mouse / Rest Mode** with a live floating progress ring.
- **Translucent Desktop Overlay & OS-Wide Typing** — Frameless, always-on-top, non-focus-stealing glass overlay that lets you see Chrome, editors, or chat windows underneath and type directly into them (`wtype` / `ydotool` / `xdotool` on Linux, native Win32 `SendInput` on Windows, plus clipboard sync).
- **3-Stage Interactive Startup Experience** — Opens with a 60 FPS biometric iris animation, an interactive 4-page animated **Setup & Eye-Movement Guide** (lighting comparison, realistic eye movement, dwell typing, and 5-second pause — toggleable via *"Do not show again"*), and a `5 → 0` **"Start Typing"** countdown.
- **Complete 6-Zone Gaze Keyboard (EN & TR)** — Full hands-free access to letters, **Shift / Caps Lock**, **Numbers (`0–9`)**, **Symbols**, **Enter / Backspace / Undo / Copy / Clear**, and offline frequency/bigram **Word Predictions** in both English and Turkish (`Ç, Ğ, İ, Ö, Ş, Ü`).
- **11-Feature CV & Blink-Tolerant Dwell** — MediaPipe `FaceLandmarker` (`RunningMode.VIDEO`) extracts 8 normalized iris/eye ratios + 3D head-pose angles (`yaw`, `pitch`, `roll`) while EAR blink gating freezes dwell progress smoothly through natural blinks.
- **Quick 12s Calibration & Session Quality Gate** — Rapid startup adaptation plus full multi-round **Improve Accuracy** sessions with automated Fisher separation, cluster tightness, balance, outlier rejection, and real **before → after** accuracy impact scoring.
- **100% Offline & Private** — Zero cloud APIs or external telemetry; all webcam frames, calibration sessions, and ML training stay strictly on your local device.

---

## Architecture & ML Benchmarks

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

Evaluated on **4,068 clean gaze samples** across 6 anonymized participants (`subject_01`–`subject_06`) using **Holdout (20%)**, **5-Fold Stratified CV**, and **Cross-Session GroupKFold CV** (testing on completely unseen sessions to prevent consecutive-frame leakage):

| Algorithm | Holdout (20%) | 5-Fold Stratified CV | Cross-Session CV (Unseen Session) |
| :--- | :---: | :---: | :---: |
| **Neural Network (MLP)** | **97.05%** *(98.26% baseline)* | 96.53% | 73.79% |
| **SVM (RBF)** | **97.05%** | **96.68%** | 71.87% |
| **K-Nearest Neighbors (KNN)** | 96.31% | 96.37% | **77.27%** |
| **Gradient Boosting (GB)** | 95.70% | 94.65% | 75.54% |
| **Random Forest (RF)** | 95.45% | 94.78% | 75.77% |

> **Why report Cross-Session CV alongside Holdout?** Random frame splits achieve ~97–98%, while completely unseen sessions start around ~74–77% due to unique eye geometry, seating distance, and camera angle. Running OptiType's **12-second Quick Calibration** adapts the model to your session and rapidly bridges that gap.

---

## Languages, Frameworks & Technical Tools

### Core Language & Desktop UI
<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PySide6_(Qt_6)-41CD52?style=for-the-badge&logo=qt&logoColor=05070E" alt="PySide6 Qt 6" />
  <img src="https://img.shields.io/badge/Custom_Frameless_QSS-18A0F8?style=for-the-badge&logo=qt&logoColor=white" alt="Frameless QSS" />
</p>

### Computer Vision & Machine Learning
<p>
  <img src="https://img.shields.io/badge/MediaPipe_478-0097A7?style=for-the-badge&logo=google&logoColor=white" alt="MediaPipe" />
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white" alt="Matplotlib" />
</p>

### Packaging, OS Integration & Verification
<p>
  <img src="https://img.shields.io/badge/PyInstaller-2B5B84?style=for-the-badge&logo=python&logoColor=white" alt="PyInstaller" />
  <img src="https://img.shields.io/badge/Debian_.deb-A81D33?style=for-the-badge&logo=debian&logoColor=white" alt="Debian" />
  <img src="https://img.shields.io/badge/AppImage-2C7BE5?style=for-the-badge&logo=linux&logoColor=white" alt="AppImage" />
  <img src="https://img.shields.io/badge/Inno_Setup_6-0078D6?style=for-the-badge&logo=windows&logoColor=white" alt="Inno Setup 6" />
  <img src="https://img.shields.io/badge/Win32_SendInput_%2F_wtype_%2F_xdotool-18181B?style=for-the-badge&logo=gnubash&logoColor=white" alt="OS Keystroke Injection" />
  <img src="https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="pytest" />
</p>

---

## Creator

<div align="left">
  <a href="https://www.moha5o.me">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/brand/MP_LOGO_Light.svg" />
      <source media="(prefers-color-scheme: light)" srcset="assets/brand/MP_LOGO_Dark.svg" />
      <img src="assets/brand/MP_LOGO_Dark.svg" alt="Eng. Mohamed Alzarzour" width="56" />
    </picture>
  </a>
  <br />
  <strong>Eng. Mohamed Alzarzour</strong> — Computer Engineer, Full-Stack &amp; AI Systems Architect
  <br />
  <sub>Academic Supervisor: Dr. Öğr. Üyesi Ammar Mohammed Ali Al-Qadasi · Computer Engineering, Karabük University</sub>
  <br />
  <a href="https://www.moha5o.me">Website</a> ·
  <a href="https://optitype.moha5o.me">OptiType Web</a> ·
  <a href="https://github.com/mohamed-alzarzour/OptiType-Website">Website Repo</a> ·
  <a href="https://github.com/mohamed-alzarzour">GitHub</a> ·
  <a href="https://www.linkedin.com/in/mohamed-alzarzour/">LinkedIn</a> ·
  <a href="https://www.instagram.com/moha5o/">Instagram</a>
</div>

---

## License & Usage

**Free to Use (Application) · All Rights Reserved (Source Code & Assets).**

The compiled **OptiType** desktop releases (`.deb`, `.AppImage`, `.tar.gz`, `.exe`, and portable `.zip`) distributed via **[optitype.moha5o.me](https://optitype.moha5o.me)** and official **GitHub Releases** are **free to download and use** for personal, educational, and accessibility purposes.

This repository is published for portfolio, showcase, and official release distribution purposes only. Copying, modifying, redistributing, reverse-engineering, or using the source code, datasets, trained models, project screenshots, logos, or brand assets — in whole or in part, commercially or non-commercially — is **strictly not permitted** without prior written permission from the author. See [LICENSE](LICENSE) for full terms.
