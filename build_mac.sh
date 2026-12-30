#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "=========================================================="
echo "  Compilazione BimbiSafe per macOS (BimbiSafe.app + DMG)"
echo "=========================================================="
echo ""

# Verifica che la licenza degli strumenti Xcode/Apple sia stata accettata (richiesta da 'lipo' in PyInstaller)
if ! /usr/bin/lipo -info /bin/ls >/dev/null 2>&1; then
    echo "[AZIONE RICHIESTA] Prima di compilare su questo Mac devi accettare la licenza di Xcode."
    echo "Esegui questo comando nel Terminale (ti chiederà la password del Mac):"
    echo ""
    echo "    sudo xcodebuild -license accept"
    echo ""
    echo "Poi rilancia ./build_mac.sh"
    exit 1
fi

# Individua Python 3.12 / Homebrew / sistema se .venv non esiste ancora
if [ ! -x ".venv/bin/python" ]; then
    PY_BIN=""
    for candidate in \
        "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3" \
        "/opt/homebrew/bin/python3" \
        "/usr/local/bin/python3" \
        "$(command -v python3 || true)"; do
        if [ -n "${candidate}" ] && [ -x "${candidate}" ]; then
            PY_BIN="${candidate}"
            break
        fi
    done
    if [ -z "${PY_BIN}" ]; then
        echo "[ERRORE] Python 3 non trovato su questo Mac."
        exit 1
    fi
    echo "[1/5] Creazione ambiente virtuale (.venv) con ${PY_BIN}..."
    "${PY_BIN}" -m venv .venv
else
    echo "[1/5] Ambiente virtuale (.venv) già presente."
fi

if ! .venv/bin/python -c "import onnxruntime, cv2, webview, PyInstaller" >/dev/null 2>&1; then
    echo ""
    echo "[2/5] Installazione dipendenze e PyInstaller..."
    .venv/bin/pip install --prefer-binary -r requirements.txt pyinstaller
else
    echo "[2/5] Dipendenze e PyInstaller già installati."
fi

echo ""
echo "[3/5] Verifica modelli AI locali..."
.venv/bin/python download_models.py

echo ""
echo "[4/5] Creazione pacchetto BimbiSafe.app con PyInstaller..."
rm -rf build dist/BimbiSafe dist/BimbiSafe.app dist/BimbiSafe_Mac.dmg dist/BimbiSafe_Mac_Portable.zip
export PYINSTALLER_CONFIG_DIR="${SCRIPT_DIR}/build/.pyinstaller_cache"
.venv/bin/pyinstaller --noconfirm --clean BimbiSafe.spec

# Rimuove la cartella intermedia dist/BimbiSafe lasciando solo il bundle .app pulito
rm -rf dist/BimbiSafe

# Firma ad-hoc richiesta su Apple Silicon per bundle .app standalone
codesign --force --deep --sign - dist/BimbiSafe.app

echo ""
echo "[5/5] Creazione pacchetti distribuibili (.dmg e .zip)..."
ditto -c -k --sequesterRsrc --keepParent dist/BimbiSafe.app dist/BimbiSafe_Mac_Portable.zip

DMG_STAGE="$(mktemp -d)"
cp -R dist/BimbiSafe.app "${DMG_STAGE}/BimbiSafe.app"
ln -s /Applications "${DMG_STAGE}/Applications"
hdiutil create -volname "BimbiSafe" -srcfolder "${DMG_STAGE}" -ov -format UDZO dist/BimbiSafe_Mac.dmg >/dev/null
rm -rf "${DMG_STAGE}"

echo ""
echo "=========================================================="
echo "  COMPILAZIONE MAC COMPLETATA CON SUCCESSO!"
echo "=========================================================="
echo "  App pronta all'uso : dist/BimbiSafe.app"
echo "  Installer DMG      : dist/BimbiSafe_Mac.dmg"
echo "  ZIP portatile      : dist/BimbiSafe_Mac_Portable.zip"
echo "=========================================================="
