# -*- mode: python ; coding: utf-8 -*-
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs

block_cipher = None
ROOT = Path(SPECPATH)

datas = [
    (str(ROOT / "models" / "buffalo_l" / "det_10g.onnx"), "models/buffalo_l"),
    (str(ROOT / "models" / "buffalo_l" / "w600k_r50.onnx"), "models/buffalo_l"),
    (str(ROOT / "models" / "fairface_age" / "model_quantized.onnx"), "models/fairface_age"),
    (str(ROOT / "assets" / "bimbisafe.png"), "assets"),
    (str(ROOT / "assets" / "bimbisafe.ico"), "assets"),
]
if (ROOT / "assets" / "bimbisafe.icns").exists():
    datas.append((str(ROOT / "assets" / "bimbisafe.icns"), "assets"))

binaries = []
hiddenimports = []

# Includi il binario ffmpeg integrato in imageio_ffmpeg
datas += collect_data_files("imageio_ffmpeg")
binaries += collect_dynamic_libs("imageio_ffmpeg")

# Includi le librerie dinamiche di ONNX Runtime
datas += collect_data_files("onnxruntime")
binaries += collect_dynamic_libs("onnxruntime")

# Includi pywebview e i backend specifici di piattaforma (Windows .NET / macOS Cocoa+WebKit)
platform_pkgs = ["webview"]
if sys.platform == "win32":
    platform_pkgs += ["clr_loader", "pythonnet"]
elif sys.platform == "darwin":
    hiddenimports += [
        "webview.platforms.cocoa",
        "AppKit",
        "Foundation",
        "WebKit",
        "Quartz",
        "Security",
        "UniformTypeIdentifiers",
    ]

for pkg in platform_pkgs:
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception:
        pass

a = Analysis(
    [str(ROOT / "bimbisafe_app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "scipy", "pytest", "unittest"],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

if sys.platform == "win32":
    icon_file = str(ROOT / "assets" / "bimbisafe.ico")
elif sys.platform == "darwin":
    icon_file = str(ROOT / "assets" / "bimbisafe.icns")
else:
    icon_file = str(ROOT / "assets" / "bimbisafe.png")

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="BimbiSafe",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=icon_file,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="BimbiSafe",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="BimbiSafe.app",
        icon=icon_file,
        bundle_identifier="local.bimbisafe.app",
        info_plist={
            "CFBundleName": "BimbiSafe",
            "CFBundleDisplayName": "BimbiSafe",
            "CFBundleShortVersionString": "1.0.0",
            "CFBundleVersion": "1.0.0",
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "12.0",
        },
    )
