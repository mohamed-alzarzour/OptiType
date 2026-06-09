#!/bin/bash
# ──────────────────────────────────────────────
# Build OptiType — Eye-Based Typing System (Linux)
# ──────────────────────────────────────────────
set -e

echo "═══ OptiType — Linux Build ═══"
echo ""

# 1. Install dependencies
echo "[1/4] Installing dependencies..."
pip install -r requirements.txt
pip install pyinstaller

# 2. Clean old builds
echo "[2/4] Cleaning old builds..."
rm -rf build/ dist/

# 3. Build with PyInstaller
echo "[3/4] Building application..."
pyinstaller build.spec

# 4. Make executable
echo "[4/4] Setting permissions..."
chmod +x dist/OptiType/OptiType

echo ""
echo "═══ Build complete! ═══"
echo "  Run:     ./dist/OptiType/OptiType"
echo "  Package: cd dist && tar czf OptiType_linux.tar.gz OptiType/"
echo ""
