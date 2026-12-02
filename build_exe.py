from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SPEC_PATH = ROOT_DIR / "MangaColorizer.spec"
DIST_APP_DIR = ROOT_DIR / "dist" / "MangaColorizer"
DIST_ZIP_PATH = ROOT_DIR / "dist" / "MangaColorizer-Windows-x64.zip"
BUILD_VENV_PY = ROOT_DIR / ".venv_build" / "Scripts" / "python.exe"
BUILD_PYINSTALLER = ROOT_DIR / ".venv_build" / "Scripts" / "pyinstaller.exe"


def _dir_size_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024 * 1024)


def main() -> None:
    for model_name in ("generator.onnx", "denoiser.onnx"):
        model_path = ROOT_DIR / "models" / model_name
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Missing {model_path}. Run export_onnx.py first."
            )

    if not BUILD_PYINSTALLER.is_file():
        raise FileNotFoundError(
            f"Missing {BUILD_PYINSTALLER}. Create .venv_build with PyInstaller and onnxruntime-directml first."
        )

    if DIST_APP_DIR.exists():
        shutil.rmtree(DIST_APP_DIR)
    if DIST_ZIP_PATH.exists():
        DIST_ZIP_PATH.unlink()

    print("Building MangaColorizer.exe via PyInstaller...", flush=True)
    subprocess.run(
        [str(BUILD_PYINSTALLER), "--clean", "--noconfirm", str(SPEC_PATH)],
        cwd=str(ROOT_DIR),
        check=True,
    )

    if not (DIST_APP_DIR / "MangaColorizer.exe").is_file():
        raise RuntimeError("PyInstaller finished but MangaColorizer.exe was not produced.")

    print(f"Creating portable archive {DIST_ZIP_PATH.name}...", flush=True)
    with zipfile.ZipFile(
        DIST_ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as zf:
        for file_path in sorted(DIST_APP_DIR.rglob("*")):
            if file_path.is_file():
                arcname = Path("MangaColorizer") / file_path.relative_to(DIST_APP_DIR)
                zf.write(file_path, arcname=str(arcname))

    folder_mb = _dir_size_mb(DIST_APP_DIR)
    zip_mb = DIST_ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"Build complete:", flush=True)
    print(f"  Folder: {DIST_APP_DIR} ({folder_mb:.1f} MB)", flush=True)
    print(f"  ZIP:    {DIST_ZIP_PATH} ({zip_mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
