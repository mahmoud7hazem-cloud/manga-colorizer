# Manga Colorizer

Colorize black-and-white manga PDFs, CBZ/CBR/CB7/CBT comic archives, EPUBs, page images, or folders into full color directly on your Windows PC — completely offline, with no setup or coding required.

### **[Download for Windows (`MangaColorizer-Setup.exe`)](https://github.com/mahmoud7hazem-cloud/manga-colorizer/releases/latest/download/MangaColorizer-Setup.exe)**

*(If the direct link isn't active yet, check the [Releases page](https://github.com/mahmoud7hazem-cloud/manga-colorizer/releases/latest).)*

---

## How to Install & Use

1. **Download & double-click `MangaColorizer-Setup.exe`**
   - *Note:* If Windows shows **"Windows protected your PC"**, click **More info → Run anyway** (normal for free indie apps without a paid code-signing certificate).
2. **Click Install**
   - No admin password or Python needed. Adds a **Manga Colorizer** icon to your Desktop and Start Menu, and opens automatically.
3. **Drop your manga & click Colorize Manga**
   - Works with **PDF, CBZ, CBR, CB7, CBT, EPUB, XPS, ZIP**, **page images** (`PNG`, `JPG`, `WebP`, `AVIF`, `TIFF`, `GIF`, `BMP`), or **whole folders** (and lets you convert **PDF ↔ CBZ** in Settings).
   - Drag the **Before / After slider** live while pages finish, and pause or resume anytime with **Skip already colored files**.

---

## Works on Your PC?

- **OS:** Windows 10 or Windows 11 (64-bit)
- **Graphics Card:** Works on **NVIDIA, AMD, and Intel** GPUs automatically (with CPU fallback if no GPU is used)
- **Offline:** Yes — the AI colorizer model is built right into the installer
- **Disk Space:** ~350 MB free

---

## Free / Open-Source Manga to Try

- **Ubunchu!** (Hiroshi Seo — *CC BY-NC-SA*): [alankent/Ubunchu](https://github.com/alankent/Ubunchu) / [publicdesert/ubunchu_english](https://github.com/publicdesert/ubunchu_english)
- **Give My Regards to Black Jack** (Shuho Sato — royalty-free secondary use)
- **Bound by Law?** (Duke Center for the Study of the Public Domain — *CC BY-NC-SA* PDFs)

---

<details>
<summary>For developers: run or build from source</summary>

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

### Rebuild the 1-Click Installer (`MangaColorizer-Setup.exe`)
1. Export PyTorch weights to ONNX and verify parity:
   ```powershell
   .venv\Scripts\python.exe export_onnx.py
   ```
2. Build `dist/MangaColorizer-Setup.exe` (add `--zip` for a portable ZIP):
   ```powershell
   .venv_build\Scripts\python.exe build_exe.py
   ```

</details>

---

## Credits

- Colorization architecture & weights: [manga-colorization-v2](https://github.com/qweasdd/manga-colorization-v2)
- Scan denoiser: **FFDNet** (`net_rgb.pth`)
