# Manga Colorizer

Turn black-and-white manga PDF volumes, single page images, or folders into full color locally on your Windows PC.

## Download & Run (1-Click Windows Installer)

1. Download **`MangaColorizer-Setup.exe`** from the **Releases** page.
2. Double-click **`MangaColorizer-Setup.exe`** — no Python or admin password needed.
3. Click **Install** (creates Desktop & Start Menu shortcuts and launches **Manga Colorizer**).

*(Prefer a portable ZIP without an installer? Grab `MangaColorizer-Windows-x64.zip` from Releases or build with `--zip`.)*

- Works offline with the AI model built in.
- Uses **DirectML GPU acceleration** on NVIDIA, AMD, and Intel graphics cards (with automatic CPU fallback).
- Supports **Skip already colored files** so you can pause and resume multi-volume PDF batches anytime.

---

## Run from Source (Python)

### Option A: ONNX + DirectML (Any Windows GPU, lightweight)
```powershell
python -m venv .venv
.venv\Scripts\pip install onnxruntime-directml numpy pillow pymupdf
python manga_colorizer_gui.py
```
Place `generator.onnx` and `denoiser.onnx` inside `models/` (generated via `export_onnx.py` below).

### Option B: PyTorch + CUDA (NVIDIA GPUs + CLI batch scripts)
```powershell
git clone https://github.com/qweasdd/manga-colorization-v2.git
python -m venv .venv
# Install PyTorch CUDA + requirements and place generator.zip / net_rgb.pth inside manga-colorization-v2/
python manga_colorizer_gui.py
```
You can also double-click `Run Manga Colorizer.bat` or run `Create Desktop Shortcut.bat`.
For headless CLI batch volume processing:
```powershell
python colorize_volumes.py --start 1 --end 14
```

---

## Rebuild the Portable `.exe`

1. Export the PyTorch weights to ONNX and verify parity:
   ```powershell
   .venv\Scripts\python.exe export_onnx.py
   ```
2. Build `dist/MangaColorizer/MangaColorizer.exe` and `dist/MangaColorizer-Windows-x64.zip`:
   ```powershell
   .venv_build\Scripts\python.exe build_exe.py
   ```

---

## Free / Open-Source Manga to Try

- **Ubunchu!** (Hiroshi Seo, CC BY-NC-SA): [alankent/Ubunchu](https://github.com/alankent/Ubunchu) / [publicdesert/ubunchu_english](https://github.com/publicdesert/ubunchu_english)
- **Give My Regards to Black Jack** (Shuho Sato, royalty-free secondary use)

---

## Credits

- Colorization architecture & weights: [manga-colorization-v2](https://github.com/qweasdd/manga-colorization-v2)
- Scan denoiser: **FFDNet** (`net_rgb.pth`)
