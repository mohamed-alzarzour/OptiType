<div align="center">
  <img src="assets/logo-256.png" alt="OptiType Logo" width="150"/>
  <h1>OptiType — Eye-Based Typing System</h1>
  <p><strong>A fast, accurate, and completely free AI-powered application that lets you type using only your eyes.</strong></p>

  [![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
  [![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.0-orange?style=for-the-badge&logo=google&logoColor=white)](https://mediapipe.dev/)
  [![OpenCV](https://img.shields.io/badge/OpenCV-4.8.0-red?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
  [![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3.0-yellow?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
  [![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](#license)
</div>

---

## 🎯 What is OptiType?
**OptiType** is an accessibility software designed to assist individuals with motor disabilities or those who simply want hands-free control. By capturing your eye movements through a standard webcam, OptiType translates your gaze into keystrokes on an on-screen keyboard using real-time machine learning.

**No specialized hardware required.** Just a standard webcam and good lighting.

## ✨ Key Features
- **🎯 97%+ Accuracy:** Built on 5 distinct Machine Learning models (Gradient Boosting, SVM, Random Forest, MLP, KNN).
- **🚀 Ultra-Low Latency:** Optimized to predict gaze zones in under 50ms per frame.
- **👁️ 8-Point Feature Extraction:** Analyzes Pupil position, Eye Aspect Ratio (EAR), and Vertical/Horizontal Iris Ratios using Google MediaPipe Face Mesh.
- **📊 Interactive Analytics:** Visualizes real-time performance, confidence metrics, and training insights directly in the app.
- **⚙️ Personalized Calibration:** Collect your own data and retrain the model on the fly to perfectly match your eye shape and lighting conditions.
- **🔒 100% Private:** Operates entirely offline. No data is sent to the cloud.
- **🌍 Cross-Platform:** Available as a `.exe` installer for Windows and an `.AppImage` for Linux.

---

## 🛠️ Architecture & Core Components
OptiType is built using a modular Python architecture:
- `app.py`: The main GUI interface, managing state, camera loops, and real-time UI rendering.
- `features.py`: The core computer vision module utilizing **MediaPipe Face Landmarker** to extract 8 critical geometric features.
- `train_model.py`: Handles dataset loading, hyperparameter grid-search, and evaluation of 5 different Scikit-Learn classifiers.
- `eye_typer.py`: Translates raw gaze zones (TL, TM, TR, BL, BM, BR) into a structured typing matrix.
- `training_insights.py`: Generates the analytics and visual confusion matrices for model evaluation.

---

## 🚀 Getting Started

### 1. Download Ready-to-use Versions
The easiest way to use OptiType is to download the compiled release:
- **[Download for Windows & Linux](https://github.com/mohamed-alzarzour/OptiType/releases)**

### 2. Run from Source (Developers)
If you wish to modify the code, build the project, or contribute:

**Prerequisites:**
- Python 3.9+ installed
- A working webcam

**Installation:**
```bash
# Clone the repository
git clone https://github.com/mohamed-alzarzour/OptiType.git
cd OptiType

# Create a virtual environment (Recommended)
python -m venv venv

# Activate the virtual environment
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

**Run the app:**
```bash
python app.py
```

---

## 🧪 How it Works (Under the Hood)
1. **Face Mesh Tracking:** We use `MediaPipe` to locate 478 3D landmarks on the user's face.
2. **Feature Extraction:** `features.py` extracts exactly 8 features:
   - Left & Right Horizontal Iris Placement
   - Left & Right Vertical Ratio (Iris between upper/lower eyelids)
   - Left & Right Eye Aspect Ratio (EAR)
   - Left & Right Iris Y position relative to eye corners
3. **Machine Learning:** These features are passed into a pre-trained **Gradient Boosting Classifier** (or whichever model you select in settings) to classify the gaze into 1 of 6 screen zones.
4. **Typing Logic:** Dwelling on a specific key zone for a set threshold (e.g., 1.5 seconds) triggers a keystroke.

---

## 📦 Building from Source
You can compile your own executables using the provided scripts. Note that you must have PyInstaller installed (`pip install pyinstaller`).

**Windows:**
```cmd
build_windows.bat
```
*(You will need [Inno Setup](https://jrsoftware.org/isinfo.php) to compile `installer.iss` into a final setup wizard).*

**Linux:**
```bash
chmod +x build_linux.sh
./build_linux.sh
```

---

## 👨‍💻 Developer
Developed by **Mohamed Alzarzour** as a major academic project. 
- [LinkedIn](https://www.linkedin.com/in/mohamed-alzarzour/)
- [GitHub](https://github.com/mohamed-alzarzour)
- [Website](https://mohamed-alzarzour.github.io/OptiType-Website/)

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
