# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_dynamic_libs

ort_bins = collect_dynamic_libs("onnxruntime")

a = Analysis(
    ["manga_colorizer_gui.py"],
    pathex=[],
    binaries=ort_bins,
    datas=[
        ("ui", "ui"),
        ("models/generator.onnx", "models"),
        ("models/denoiser.onnx", "models"),
    ],
    hiddenimports=[
        "onnxruntime",
        "PIL._tkinter_finder",
        "tkinter",
        "tkinter.filedialog",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "torch",
        "torchvision",
        "cv2",
        "matplotlib",
        "scipy",
        "sympy",
        "pandas",
        "pytest",
        "onnx",
        "ml_dtypes",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MangaColorizer",
    icon="assets/app.ico",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="MangaColorizer",
)
