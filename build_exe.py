from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SPEC_PATH = ROOT_DIR / "MangaColorizer.spec"
ISS_PATH = ROOT_DIR / "installer.iss"
DIST_APP_DIR = ROOT_DIR / "dist" / "MangaColorizer"
DIST_SETUP_EXE = ROOT_DIR / "dist" / "MangaColorizer-Setup.exe"
DIST_ZIP_PATH = ROOT_DIR / "dist" / "MangaColorizer-Windows-x64.zip"
BUILD_PYINSTALLER = ROOT_DIR / ".venv_build" / "Scripts" / "pyinstaller.exe"


def _dir_size_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024 * 1024)


def _find_iscc() -> Path:
    from_path = shutil.which("iscc")
    if from_path:
        return Path(from_path)
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Inno Setup 6"
        / "ISCC.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        / "Inno Setup 6"
        / "ISCC.exe",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Inno Setup 6 (ISCC.exe) not found. Install via: winget install JRSoftware.InnoSetup"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MangaColorizer.exe and 1-click Windows installer.")
    parser.add_argument("--zip", action="store_true", help="Also build portable ZIP archive.")
    args = parser.parse_args()

    for model_name in ("generator.onnx", "denoiser.onnx"):
        model_path = ROOT_DIR / "models" / model_name
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing {model_path}. Run export_onnx.py first.")

    if not BUILD_PYINSTALLER.is_file():
        raise FileNotFoundError(
            f"Missing {BUILD_PYINSTALLER}. Create .venv_build with PyInstaller and onnxruntime-directml first."
        )

    iscc = _find_iscc()

    if DIST_APP_DIR.exists():
        shutil.rmtree(DIST_APP_DIR)
    if DIST_SETUP_EXE.exists():
        DIST_SETUP_EXE.unlink()

    print("Building MangaColorizer.exe via PyInstaller...", flush=True)
    subprocess.run(
        [str(BUILD_PYINSTALLER), "--clean", "--noconfirm", str(SPEC_PATH)],
        cwd=str(ROOT_DIR),
        check=True,
    )

    if not (DIST_APP_DIR / "MangaColorizer.exe").is_file():
        raise RuntimeError("PyInstaller finished but MangaColorizer.exe was not produced.")

    print(f"Building 1-click installer with {iscc}...", flush=True)
    subprocess.run([str(iscc), str(ISS_PATH)], cwd=str(ROOT_DIR), check=True)
    if not DIST_SETUP_EXE.is_file():
        raise RuntimeError("Inno Setup finished but MangaColorizer-Setup.exe was not produced.")

    folder_mb = _dir_size_mb(DIST_APP_DIR)
    setup_mb = DIST_SETUP_EXE.stat().st_size / (1024 * 1024)
    print("Build complete:", flush=True)
    print(f"  App folder: {DIST_APP_DIR} ({folder_mb:.1f} MB)", flush=True)
    print(f"  Installer:  {DIST_SETUP_EXE} ({setup_mb:.1f} MB)", flush=True)

    if args.zip:
        if DIST_ZIP_PATH.exists():
            DIST_ZIP_PATH.unlink()
        print(f"Creating portable archive {DIST_ZIP_PATH.name}...", flush=True)
        with zipfile.ZipFile(
            DIST_ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as zf:
            for file_path in sorted(DIST_APP_DIR.rglob("*")):
                if file_path.is_file():
                    arcname = Path("MangaColorizer") / file_path.relative_to(DIST_APP_DIR)
                    zf.write(file_path, arcname=str(arcname))
        zip_mb = DIST_ZIP_PATH.stat().st_size / (1024 * 1024)
        print(f"  ZIP:        {DIST_ZIP_PATH} ({zip_mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
