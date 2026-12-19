#!/usr/bin/env bash
# ==============================================================================
# OptiType v8.0 — Debian / Ubuntu Package Builder (.deb + .tar.gz + .AppImage)
# ==============================================================================
set -euo pipefail

VERSION="8.0.0"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="$SCRIPT_DIR/out"
WORK_DIR="$SCRIPT_DIR/work"

cd "$ROOT_DIR"
echo "=== OptiType v${VERSION} — Debian / Linux Build ==="

PYTHON_BIN="${PYTHON_BIN:-python3}"
if [[ -x "$ROOT_DIR/EBTSenv/bin/python" ]]; then
  PYTHON_BIN="$ROOT_DIR/EBTSenv/bin/python"
fi

echo "[1/5] Checking PyInstaller..."
"$PYTHON_BIN" -m pip install --quiet pyinstaller

echo "[2/5] Rebuilding ML models for active Python/scikit-learn environment..."
PYTHONPATH="$ROOT_DIR/src" "$PYTHON_BIN" -c "
from optitype.ml import trainer
df = trainer.assemble_dataset()
res = trainer.train_all_models(df)
trainer.save_all_models(res)
print(f'Rebuilt {len(res)} models on {len(df)} samples (best: {res[0][\"name\"]} {res[0][\"accuracy\"]:.1%})')
"

echo "[3/5] Building standalone bundle via PyInstaller..."
rm -rf "$ROOT_DIR/build" "$ROOT_DIR/dist" "$WORK_DIR" "$OUT_DIR"
mkdir -p "$OUT_DIR" "$WORK_DIR"
"$PYTHON_BIN" -m PyInstaller --clean --noconfirm packaging/build.spec
chmod +x "$ROOT_DIR/dist/OptiType/OptiType"

echo "[4/5] Creating Debian package (optitype_${VERSION}_amd64.deb) & portable tarball..."
DEB_ROOT="$WORK_DIR/deb"
mkdir -p "$DEB_ROOT/DEBIAN" \
         "$DEB_ROOT/opt/optitype" \
         "$DEB_ROOT/usr/bin" \
         "$DEB_ROOT/usr/share/applications" \
         "$DEB_ROOT/usr/share/icons/hicolor/256x256/apps" \
         "$DEB_ROOT/usr/share/icons/hicolor/128x128/apps" \
         "$DEB_ROOT/usr/share/icons/hicolor/48x48/apps"

cp -a "$ROOT_DIR/dist/OptiType/." "$DEB_ROOT/opt/optitype/"

cat > "$DEB_ROOT/usr/bin/optitype" <<'LAUNCHER'
#!/usr/bin/env bash
exec /opt/optitype/OptiType "$@"
LAUNCHER
chmod 755 "$DEB_ROOT/usr/bin/optitype"

cat > "$DEB_ROOT/usr/share/applications/optitype.desktop" <<'DESKTOP'
[Desktop Entry]
Name=OptiType
Comment=ML-Powered Hands-Free Eye-Based Typing System
Exec=/usr/bin/optitype
Icon=optitype
Terminal=false
Type=Application
Categories=Utility;Accessibility;
Keywords=eye-tracking;accessibility;typing;gaze;ml;
DESKTOP

cp "$ROOT_DIR/assets/logo-256.png" "$DEB_ROOT/usr/share/icons/hicolor/256x256/apps/optitype.png"
cp "$ROOT_DIR/assets/logo-128.png" "$DEB_ROOT/usr/share/icons/hicolor/128x128/apps/optitype.png"
cp "$ROOT_DIR/assets/logo-48.png"  "$DEB_ROOT/usr/share/icons/hicolor/48x48/apps/optitype.png"

INSTALLED_KB="$(du -sk "$DEB_ROOT/opt/optitype" | awk '{print $1}')"
cat > "$DEB_ROOT/DEBIAN/control" <<CONTROL
Package: optitype
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: amd64
Maintainer: Mohamed Alzarzour <mhamd200211@gmail.com>
Depends: libgl1, libglib2.0-0, libxcb-cursor0, libxkbcommon0, libegl1, libfontconfig1
Recommends: xdotool, wtype
Installed-Size: ${INSTALLED_KB}
Description: OptiType — ML-Powered Eye-Based Typing System
 Hands-free gaze-based typing application built with PySide6 (Qt 6),
 MediaPipe Face Landmarker, and scikit-learn. Supports translucent
 desktop overlay typing, offline EN/TR word prediction, blink filtering,
 and personalized model calibration.
CONTROL

dpkg-deb --build --root-owner-group "$DEB_ROOT" "$OUT_DIR/optitype_${VERSION}_amd64.deb"
tar -czf "$OUT_DIR/OptiType_${VERSION}_linux_x86_64.tar.gz" -C "$ROOT_DIR/dist" OptiType

echo "[5/5] Building AppImage (if appimagetool is installed)..."
APPIMAGETOOL_BIN=""
if command -v appimagetool >/dev/null 2>&1; then
  APPIMAGETOOL_BIN="$(command -v appimagetool)"
elif [[ -x "$SCRIPT_DIR/appimagetool-x86_64.AppImage" ]]; then
  APPIMAGETOOL_BIN="$SCRIPT_DIR/appimagetool-x86_64.AppImage"
fi

if [[ -n "$APPIMAGETOOL_BIN" ]]; then
  APPDIR="$WORK_DIR/OptiType.AppDir"
  mkdir -p "$APPDIR/usr/bin"
  cp -a "$ROOT_DIR/dist/OptiType/." "$APPDIR/usr/bin/"
  cp "$ROOT_DIR/assets/logo-256.png" "$APPDIR/optitype.png"
  ln -sf optitype.png "$APPDIR/.DirIcon"
  cp "$DEB_ROOT/usr/share/applications/optitype.desktop" "$APPDIR/optitype.desktop"
  sed -i 's|Exec=/usr/bin/optitype|Exec=OptiType|' "$APPDIR/optitype.desktop"
  cat > "$APPDIR/AppRun" <<'APPRUN'
#!/usr/bin/env bash
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/bin/OptiType" "$@"
APPRUN
  chmod 755 "$APPDIR/AppRun"
  ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$APPIMAGETOOL_BIN" "$APPDIR" "$OUT_DIR/OptiType-${VERSION}-x86_64.AppImage"
else
  echo "Note: appimagetool not found — skipping .AppImage."
  echo "To build .AppImage too, download appimagetool once:"
  echo "  wget -O packaging/appimagetool-x86_64.AppImage https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
  echo "  chmod +x packaging/appimagetool-x86_64.AppImage"
  echo "  ./packaging/build_debian.sh"
fi

echo ""
echo "=== Build Complete! Artifacts in $OUT_DIR ==="
ls -lh "$OUT_DIR"
