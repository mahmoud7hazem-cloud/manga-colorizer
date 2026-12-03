from __future__ import annotations

import importlib.util
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

from PIL import Image

if getattr(sys, "frozen", False):
    BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    APP_DIR = Path(sys.executable).resolve().parent
else:
    BUNDLE_DIR = Path(__file__).resolve().parent
    APP_DIR = BUNDLE_DIR

ROOT_DIR = APP_DIR
REPO_DIR = APP_DIR / "manga-colorization-v2"
GENERATOR_PATH = REPO_DIR / "networks" / "generator.zip"
EXTRACTOR_PATH = REPO_DIR / "networks" / "extractor.pth"
DENOISER_WEIGHTS_PATH = REPO_DIR / "denoising" / "models" / "net_rgb.pth"

ONNX_MODELS_DIR = (
    BUNDLE_DIR / "models" if (BUNDLE_DIR / "models").is_dir() else APP_DIR / "models"
)
ONNX_GENERATOR_PATH = ONNX_MODELS_DIR / "generator.onnx"
ONNX_DENOISER_PATH = ONNX_MODELS_DIR / "denoiser.onnx"

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".jfif",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".gif",
    ".avif",
    ".jp2",
    ".ppm",
}
DOCUMENT_EXTENSIONS = {".pdf", ".epub", ".xps"}
ZIP_ARCHIVE_EXTENSIONS = {".cbz", ".zip"}
TAR_ARCHIVE_EXTENSIONS = {".cbt", ".tar"}
EXT_ARCHIVE_EXTENSIONS = {".cbr", ".cb7", ".rar", ".7z"}
ARCHIVE_EXTENSIONS = (
    ZIP_ARCHIVE_EXTENSIONS | TAR_ARCHIVE_EXTENSIONS | EXT_ARCHIVE_EXTENSIONS
)
SUPPORTED_FILE_EXTENSIONS = DOCUMENT_EXTENSIONS | ARCHIVE_EXTENSIONS | IMAGE_EXTENSIONS

VALID_SIZES = (576, 768, 1024)
VALID_DPIS = (120, 150, 200, 300)

_NATURAL_CHUNK_RE = re.compile(r"(\d+)")


def _pymupdf():
    import pymupdf

    return pymupdf


def _np():
    import numpy as np

    return np


def _torch():
    import torch

    return torch


def _ort():
    import onnxruntime as ort

    return ort


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _onnx_models_available() -> bool:
    return ONNX_GENERATOR_PATH.is_file() and ONNX_DENOISER_PATH.is_file()


def _detect_windows_gpu_name() -> str:
    if sys.platform != "win32":
        return "DirectML GPU"
    try:
        import winreg

        class_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        candidates: list[str] = []
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, class_key) as root_key:
            idx = 0
            while True:
                try:
                    sub_name = winreg.EnumKey(root_key, idx)
                    idx += 1
                except OSError:
                    break
                if not sub_name.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root_key, sub_name) as sub:
                        desc, _ = winreg.QueryValueEx(sub, "DriverDesc")
                except OSError:
                    continue
                desc_str = str(desc).strip()
                lower = desc_str.lower()
                if not desc_str or any(
                    bad in lower for bad in ("microsoft basic", "virtual", "remote")
                ):
                    continue
                candidates.append(desc_str)
        for name in candidates:
            if any(vendor in name.lower() for vendor in ("nvidia", "amd", "radeon", "intel")):
                return name
        if candidates:
            return candidates[0]
    except Exception:
        pass
    return "DirectML GPU"


@dataclass(slots=True)
class ColorizeConfig:
    input_path: Path
    input_mode: str  # "pdf" | "cbz" | "image" | "folder"
    output_path: Path
    device: str = "cuda"
    size: int = 576
    denoise: bool = True
    denoise_sigma: int = 25
    dpi: int = 150
    page_range: str = ""
    stitch_folder_pdf: bool = False
    output_format: str = "auto"  # "auto" | "pdf" | "cbz"


def detect_device_info() -> tuple[bool, str]:
    """Return (has_gpu, human_readable_device_name)."""
    if _onnx_models_available() and _has_module("onnxruntime"):
        try:
            providers = _ort().get_available_providers()
            if "DmlExecutionProvider" in providers:
                return True, f"{_detect_windows_gpu_name()} (DirectML)"
        except Exception:
            pass

    if _has_module("torch"):
        torch = _torch()
        if torch.cuda.is_available():
            try:
                return True, torch.cuda.get_device_name(0)
            except Exception:
                return True, "CUDA GPU"

    return False, "CPU"


def natural_sort_str_key(text: str) -> list[int | str]:
    """Sort key that orders embedded numbers numerically ('ch2/p2' < 'ch10/p10')."""
    parts = _NATURAL_CHUNK_RE.split(text.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def natural_sort_key(path: Path) -> list[int | str]:
    """Sort key that orders embedded numbers numerically (page_2 < page_10)."""
    return natural_sort_str_key(path.name)


def infer_input_mode(path: Path) -> str:
    """Infer 'folder', 'pdf' (PDF/EPUB/XPS), 'cbz' (CBZ/CBR/CB7/CBT/ZIP), or 'image'."""
    if path.is_dir():
        return "folder"
    ext = path.suffix.lower()
    if ext in DOCUMENT_EXTENSIONS:
        return "pdf"
    if ext in ARCHIVE_EXTENSIONS:
        return "cbz"
    return "image"


def _is_archive_image_member(name: str) -> bool:
    norm = name.replace("\\", "/").strip("/")
    if not norm or name.endswith(("/", "\\")):
        return False
    parts = norm.split("/")
    if any(part == "__MACOSX" or part.startswith(".") for part in parts):
        return False
    return Path(parts[-1]).suffix.lower() in IMAGE_EXTENSIONS


def _is_comicinfo_member(name: str) -> bool:
    norm = name.replace("\\", "/").strip("/")
    if not norm:
        return False
    parts = norm.split("/")
    if "__MACOSX" in parts:
        return False
    return parts[-1].lower() == "comicinfo.xml"


def _list_archive_image_names(archive_path: Path) -> list[str]:
    ext = archive_path.suffix.lower()
    if ext in ZIP_ARCHIVE_EXTENSIONS:
        with zipfile.ZipFile(archive_path, "r") as zf:
            names = [
                info.filename
                for info in zf.infolist()
                if not info.is_dir() and _is_archive_image_member(info.filename)
            ]
        return sorted(names, key=natural_sort_str_key)

    if ext in TAR_ARCHIVE_EXTENSIONS:
        with tarfile.open(archive_path, "r:*") as tf:
            names = [
                m.name
                for m in tf.getmembers()
                if m.isfile() and _is_archive_image_member(m.name)
            ]
        return sorted(names, key=natural_sort_str_key)

    raise ValueError(f"Direct listing not supported for {archive_path.suffix}")


def _find_external_archivers(ext: str) -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]] = []
    seven_z_paths = [
        shutil.which("7z"),
        r"C:\Program Files\7-Zip\7z.exe",
        r"C:\Program Files (x86)\7-Zip\7z.exe",
    ]
    for p in seven_z_paths:
        if p and Path(p).is_file():
            candidates.append(("7z", str(p)))
            break

    if ext in (".cbr", ".rar"):
        unrar_paths = [
            shutil.which("unrar"),
            r"C:\Program Files\WinRAR\UnRAR.exe",
            r"C:\Program Files (x86)\WinRAR\UnRAR.exe",
        ]
        for p in unrar_paths:
            if p and Path(p).is_file():
                candidates.append(("unrar", str(p)))
                break

    tar_bin = shutil.which("tar")
    if tar_bin:
        candidates.append(("tar", tar_bin))
    return candidates


def _extract_external_archive(
    archive_path: Path, dest_dir: Path
) -> tuple[list[Path], bytes | None]:
    ext = archive_path.suffix.lower()
    tools = _find_external_archivers(ext)
    if not tools:
        raise RuntimeError(
            f"No extractor found for {archive_path.name}. Install 7-Zip or convert to .cbz."
        )

    creation_flags = (
        getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    )
    last_err = ""
    extracted_ok = False
    for kind, exe in tools:
        for existing in dest_dir.iterdir():
            if existing.is_dir():
                shutil.rmtree(existing, ignore_errors=True)
            else:
                existing.unlink(missing_ok=True)

        if kind == "7z":
            cmd = [exe, "x", "-y", f"-o{dest_dir}", str(archive_path)]
        elif kind == "unrar":
            cmd = [exe, "x", "-o+", "-y", str(archive_path), str(dest_dir)]
        else:
            cmd = [exe, "-xf", str(archive_path), "-C", str(dest_dir)]

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            creationflags=creation_flags,
        )
        if proc.returncode == 0:
            extracted_ok = True
            break
        last_err = (proc.stderr or proc.stdout or "").strip()

    if not extracted_ok:
        raise RuntimeError(
            f"Could not extract {archive_path.name}. If this is a RAR5 .cbr file, "
            f"install 7-Zip or convert it to .cbz.\n{last_err}".strip()
        )

    dest_resolved = dest_dir.resolve()
    image_files: list[Path] = []
    comicinfo_bytes: bytes | None = None

    for item in dest_dir.rglob("*"):
        if not item.is_file():
            continue
        resolved = item.resolve()
        if not resolved.is_relative_to(dest_resolved):
            continue
        rel = str(item.relative_to(dest_dir))
        if _is_comicinfo_member(rel) and comicinfo_bytes is None:
            comicinfo_bytes = item.read_bytes()
        elif _is_archive_image_member(rel):
            image_files.append(item)

    image_files.sort(key=lambda p: natural_sort_str_key(str(p.relative_to(dest_dir))))
    return image_files, comicinfo_bytes


def _read_archive_member_pil(archive_path: Path, member_name: str) -> Image.Image:
    ext = archive_path.suffix.lower()
    if ext in ZIP_ARCHIVE_EXTENSIONS:
        with zipfile.ZipFile(archive_path, "r") as zf:
            raw = zf.read(member_name)
    elif ext in TAR_ARCHIVE_EXTENSIONS:
        with tarfile.open(archive_path, "r:*") as tf:
            fobj = tf.extractfile(member_name)
            if fobj is None:
                raise FileNotFoundError(f"Archive entry not readable: {member_name}")
            raw = fobj.read()
    else:
        raise ValueError(f"Unsupported direct archive read for {archive_path.suffix}")

    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB")


def list_folder_images(folder: Path) -> list[Path]:
    """Return non-recursive image files inside folder sorted naturally."""
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")
    files = [
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(files, key=natural_sort_key)


def parse_page_range(spec: str, total_pages: int) -> list[int]:
    """Parse 1-based page specs like '1, 3-5' into sorted unique 0-based indices."""
    if total_pages <= 0:
        raise ValueError("Document has no pages.")
    cleaned = spec.strip()
    if not cleaned:
        return list(range(total_pages))

    selected: set[int] = set()
    for raw_token in cleaned.split(","):
        token = raw_token.strip()
        if not token:
            raise ValueError(f"Empty page entry in range '{spec}'.")
        if "-" in token:
            parts = token.split("-")
            if len(parts) != 2 or not parts[0].strip().isdigit() or not parts[1].strip().isdigit():
                raise ValueError(f"Invalid page range '{token}'. Use e.g. '1-5'.")
            start = int(parts[0].strip())
            end = int(parts[1].strip())
            if start < 1 or end > total_pages:
                raise ValueError(
                    f"Page range '{token}' is out of bounds (1-{total_pages})."
                )
            if start > end:
                raise ValueError(f"Reversed page range '{token}' ({start} > {end}).")
            selected.update(range(start - 1, end))
        else:
            if not token.isdigit():
                raise ValueError(f"Invalid page number '{token}'.")
            page_num = int(token)
            if page_num < 1 or page_num > total_pages:
                raise ValueError(
                    f"Page {page_num} is out of bounds (1-{total_pages})."
                )
            selected.add(page_num - 1)

    return sorted(selected)


def default_output_path(
    input_path: Path, mode: str, output_format: str = "auto"
) -> Path:
    """Suggest a non-clobbering default output path for the given input mode."""
    if mode == "pdf":
        ext = ".cbz" if output_format == "cbz" else ".pdf"
        return input_path.with_name(f"{input_path.stem}_colored{ext}")
    if mode == "cbz":
        ext = ".pdf" if output_format == "pdf" else ".cbz"
        return input_path.with_name(f"{input_path.stem}_colored{ext}")
    if mode == "image":
        return input_path.with_name(f"{input_path.stem}_colorized.png")
    if mode == "folder":
        return input_path / "colorization"
    raise ValueError(f"Unsupported input mode: {mode}")


def quick_inspect_input(input_path: Path, mode: str) -> str:
    """Return a fast metadata summary without rendering a preview pixmap."""
    if mode == "pdf":
        if not input_path.is_file():
            raise FileNotFoundError(f"File not found: {input_path}")
        with _pymupdf().open(str(input_path)) as doc:
            return f"{len(doc)} pages"

    if mode == "cbz":
        if not input_path.is_file():
            raise FileNotFoundError(f"Archive not found: {input_path}")
        ext = input_path.suffix.lower()
        if ext in ZIP_ARCHIVE_EXTENSIONS | TAR_ARCHIVE_EXTENSIONS:
            return f"{len(_list_archive_image_names(input_path))} pages"
        return f"{input_path.suffix.lstrip('.').upper()} archive"

    if mode == "image":
        if not input_path.is_file():
            raise FileNotFoundError(f"Image not found: {input_path}")
        with Image.open(input_path) as im:
            return f"{im.width}×{im.height}"

    if mode == "folder":
        return f"{len(list_folder_images(input_path))} images"

    raise ValueError(f"Unsupported input mode: {mode}")


def inspect_input(input_path: Path, mode: str) -> tuple[str, Image.Image | None]:
    """Inspect input file/folder and return (summary_text, preview_pil_or_none)."""
    if mode == "pdf":
        if not input_path.is_file():
            raise FileNotFoundError(f"File not found: {input_path}")
        ext_label = input_path.suffix.lstrip(".").upper() or "PDF"
        pymupdf = _pymupdf()
        with pymupdf.open(str(input_path)) as doc:
            count = len(doc)
            if count == 0:
                return f"{ext_label} · 0 pages", None
            pix = doc[0].get_pixmap(dpi=100, colorspace=pymupdf.csRGB, alpha=False)
            return f"{ext_label} · {count} pages", pix.pil_image()

    if mode == "cbz":
        if not input_path.is_file():
            raise FileNotFoundError(f"Archive not found: {input_path}")
        ext = input_path.suffix.lower()
        ext_label = ext.lstrip(".").upper() or "CBZ"
        if ext in ZIP_ARCHIVE_EXTENSIONS | TAR_ARCHIVE_EXTENSIONS:
            names = _list_archive_image_names(input_path)
            if not names:
                return f"{ext_label} · 0 pages", None
            preview = _read_archive_member_pil(input_path, names[0])
            return f"{ext_label} · {len(names)} pages", preview

        with tempfile.TemporaryDirectory(prefix="mc_preview_") as td:
            imgs, _ = _extract_external_archive(input_path, Path(td))
            if not imgs:
                return f"{ext_label} · 0 pages", None
            with Image.open(imgs[0]) as im:
                preview = im.convert("RGB")
            return f"{ext_label} · {len(imgs)} pages", preview

    if mode == "image":
        if not input_path.is_file():
            raise FileNotFoundError(f"Image not found: {input_path}")
        with Image.open(input_path) as im:
            rgb = im.convert("RGB")
        return f"Image · {rgb.width}×{rgb.height}", rgb

    if mode == "folder":
        images = list_folder_images(input_path)
        if not images:
            return "Folder · 0 images", None
        with Image.open(images[0]) as im:
            rgb = im.convert("RGB")
        return f"Folder · {len(images)} images", rgb

    raise ValueError(f"Unsupported input mode: {mode}")


def is_complete_pdf(pdf_path: Path, expected_pages: int) -> bool:
    """Return True if pdf_path exists, opens cleanly, and matches expected_pages."""
    if expected_pages <= 0 or not pdf_path.is_file():
        return False
    try:
        with _pymupdf().open(str(pdf_path)) as doc:
            return len(doc) == expected_pages
    except Exception:
        return False


def is_complete_cbz(cbz_path: Path, expected_pages: int) -> bool:
    """Return True if cbz_path exists, opens cleanly, and matches expected_pages."""
    if expected_pages <= 0 or not cbz_path.is_file():
        return False
    try:
        with zipfile.ZipFile(cbz_path, "r") as zf:
            count = sum(
                1
                for info in zf.infolist()
                if not info.is_dir() and _is_archive_image_member(info.filename)
            )
            return count == expected_pages
    except Exception:
        return False


def _is_nonempty_output_book(output_path: Path) -> tuple[bool, int]:
    if not output_path.is_file():
        return False, 0
    if output_path.suffix.lower() == ".cbz":
        try:
            with zipfile.ZipFile(output_path, "r") as zf:
                count = sum(
                    1
                    for info in zf.infolist()
                    if not info.is_dir() and _is_archive_image_member(info.filename)
                )
                return count > 0, count
        except Exception:
            return False, 0
    try:
        with _pymupdf().open(str(output_path)) as doc:
            return len(doc) > 0, len(doc)
    except Exception:
        return False, 0


def is_complete_output(config: ColorizeConfig) -> tuple[bool, str]:
    """Return (is_complete, reason) if config's output already exists and is valid."""
    if config.input_mode == "pdf":
        if not config.output_path.is_file() or not config.input_path.is_file():
            return False, ""
        with _pymupdf().open(str(config.input_path)) as in_doc:
            expected = len(parse_page_range(config.page_range, len(in_doc)))
        if config.output_path.suffix.lower() == ".cbz":
            if is_complete_cbz(config.output_path, expected):
                return True, f"already complete ({expected} pages)"
            return False, ""
        if is_complete_pdf(config.output_path, expected):
            return True, f"already complete ({expected} pages)"
        return False, ""

    if config.input_mode == "cbz":
        if not config.output_path.is_file() or not config.input_path.is_file():
            return False, ""
        ext = config.input_path.suffix.lower()
        if ext in ZIP_ARCHIVE_EXTENSIONS | TAR_ARCHIVE_EXTENSIONS:
            names = _list_archive_image_names(config.input_path)
            if not names:
                return False, ""
            expected = len(parse_page_range(config.page_range, len(names)))
            if config.output_path.suffix.lower() == ".pdf":
                if is_complete_pdf(config.output_path, expected):
                    return True, f"already complete ({expected} pages)"
                return False, ""
            if is_complete_cbz(config.output_path, expected):
                return True, f"already complete ({expected} pages)"
            return False, ""

        # External archives (.cbr/.cb7) write atomically via temp file + os.replace.
        ok, count = _is_nonempty_output_book(config.output_path)
        if ok:
            return True, f"already complete ({count} pages)"
        return False, ""

    if config.input_mode == "image":
        if not config.output_path.is_file():
            return False, ""
        try:
            with Image.open(config.output_path) as im:
                im.verify()
            return True, "already colored"
        except Exception:
            return False, ""

    if config.input_mode == "folder":
        if not config.input_path.is_dir() or not config.output_path.is_dir():
            return False, ""
        images = list_folder_images(config.input_path)
        if not images:
            return False, ""
        for img_path in images:
            if not (config.output_path / f"{img_path.stem}.png").is_file():
                return False, ""
        if config.stitch_folder_pdf:
            stitched = config.output_path / f"{config.input_path.name}_colored.pdf"
            if not is_complete_pdf(stitched, len(images)):
                return False, ""
        return True, f"already complete ({len(images)} images)"

    return False, ""


def validate_weights(backend: str = "torch") -> None:
    """Verify required model weight files exist before loading the model."""
    required = (
        (ONNX_GENERATOR_PATH, ONNX_DENOISER_PATH)
        if backend == "onnx"
        else (GENERATOR_PATH, DENOISER_WEIGHTS_PATH)
    )
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required model weights:\n" + "\n".join(missing)
        )


def _pil_to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _stitch_pngs_to_pdf(png_paths: list[Path], output_pdf: Path) -> None:
    if not png_paths:
        raise ValueError("No PNG files available to stitch.")
    pymupdf = _pymupdf()
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    tmp_pdf = output_pdf.with_name(f"{output_pdf.stem}.tmp.pdf")
    try:
        with pymupdf.open() as out_doc:
            for png_path in png_paths:
                with Image.open(png_path) as im:
                    w, h = im.size
                page = out_doc.new_page(width=w, height=h)
                page.insert_image(page.rect, filename=str(png_path))
            out_doc.save(str(tmp_pdf), deflate=True, garbage=3)
        os.replace(tmp_pdf, output_pdf)
    except Exception:
        if tmp_pdf.exists():
            tmp_pdf.unlink(missing_ok=True)
        raise


class _OnnxColorizer:
    """Pure numpy + Pillow + ONNX Runtime colorizer (DirectML GPU or CPU)."""

    def __init__(self, device: str) -> None:
        ort = _ort()
        avail = ort.get_available_providers()
        if device == "dml" and "DmlExecutionProvider" in avail:
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        opts = ort.SessionOptions()
        # DirectML requires sequential execution and memory pattern disabled.
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._gen_sess = ort.InferenceSession(
            str(ONNX_GENERATOR_PATH), sess_options=opts, providers=providers
        )
        self._den_sess = ort.InferenceSession(
            str(ONNX_DENOISER_PATH), sess_options=opts, providers=providers
        )
        self._gen_in_name = self._gen_sess.get_inputs()[0].name
        self._den_img_name = self._den_sess.get_inputs()[0].name
        self._den_sig_name = self._den_sess.get_inputs()[1].name

    def colorize_pil(
        self,
        image: Image.Image,
        size: int,
        denoise: bool,
        denoise_sigma: int,
    ) -> Image.Image:
        np = _np()
        rgb_img = image.convert("RGB")
        arr = np.asarray(rgb_img, dtype=np.uint8)

        if denoise:
            h, w = arr.shape[:2]
            if max(h, w) > 1200:
                ratio = max(h, w) / 1200.0
                rgb_small = rgb_img.resize(
                    (int(w / ratio), int(h / ratio)), Image.Resampling.BOX
                )
                arr = np.asarray(rgb_small, dtype=np.uint8)

            x = np.transpose(arr.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
            pad_h = x.shape[2] % 2
            pad_w = x.shape[3] % 2
            if pad_h:
                x = np.concatenate((x, x[:, :, -1:, :]), axis=2)
            if pad_w:
                x = np.concatenate((x, x[:, :, :, -1:]), axis=3)

            sigma_arr = np.array([denoise_sigma / 255.0], dtype=np.float32)
            den_out = self._den_sess.run(
                None, {self._den_img_name: x, self._den_sig_name: sigma_arr}
            )[0]
            if pad_h:
                den_out = den_out[:, :, :-1, :]
            if pad_w:
                den_out = den_out[:, :, :, :-1]
            arr = (
                (np.clip(np.transpose(den_out[0], (1, 2, 0)), 0.0, 1.0) * 255.0)
                .round()
                .astype(np.uint8)
            )

        pil_work = Image.fromarray(arr, mode="RGB")
        h, w = arr.shape[:2]
        if h < w:
            target_h = int(size * 1.5)
            ratio = h / float(target_h)
            width = int(np.ceil(w / ratio))
            resized = np.asarray(
                pil_work.resize((width, target_h), Image.Resampling.BOX), dtype=np.uint8
            )
            pad_h = 0
            pad_w = 32 - (width % 32)
            resized = np.pad(resized, ((0, 0), (0, pad_w), (0, 0)), mode="maximum")
        else:
            ratio = w / float(size)
            height = int(np.ceil(h / ratio))
            resized = np.asarray(
                pil_work.resize((size, height), Image.Resampling.BOX), dtype=np.uint8
            )
            pad_h = 32 - (height % 32)
            pad_w = 0
            resized = np.pad(resized, ((0, pad_h), (0, 0), (0, 0)), mode="maximum")

        gray = resized[:, :, 0].astype(np.float32) / 255.0
        inp = np.zeros((1, 5, gray.shape[0], gray.shape[1]), dtype=np.float32)
        inp[0, 0, :, :] = gray

        gen_out = self._gen_sess.run(None, {self._gen_in_name: inp})[0][0]
        res = np.transpose(gen_out, (1, 2, 0)) * 0.5 + 0.5
        if pad_h != 0:
            res = res[:-pad_h]
        if pad_w != 0:
            res = res[:, :-pad_w]

        out_u8 = (np.clip(res, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        return Image.fromarray(out_u8, mode="RGB")


class ColorizerEngine:
    """Dual-backend colorizer supporting ONNX Runtime (DirectML/CPU) and PyTorch (CUDA/CPU)."""

    def __init__(self, backend: str = "auto") -> None:
        if backend not in ("auto", "onnx", "torch"):
            raise ValueError(f"Unsupported backend '{backend}'.")
        self.backend = backend
        self._colorizer = None
        self._loaded_device: str | None = None
        self._loaded_backend: str | None = None

    def _resolve_backend(self) -> str:
        if self.backend in ("onnx", "torch"):
            return self.backend
        if getattr(sys, "frozen", False):
            return "onnx"
        if _onnx_models_available() and _has_module("onnxruntime"):
            if not _has_module("torch"):
                return "onnx"
            try:
                if "DmlExecutionProvider" in _ort().get_available_providers():
                    return "onnx"
            except Exception:
                pass
        return "torch"

    def ensure_loaded(
        self,
        device: str,
        on_status: Callable[[str], None] | None = None,
    ):
        resolved_backend = self._resolve_backend()

        if resolved_backend == "onnx":
            ort = _ort()
            avail = ort.get_available_providers()
            if device in ("auto", "cuda", "gpu", "dml"):
                target_dev = "dml" if "DmlExecutionProvider" in avail else "cpu"
            elif device == "cpu":
                target_dev = "cpu"
            else:
                raise ValueError(f"Unsupported device '{device}'.")

            if (
                self._colorizer is not None
                and self._loaded_backend == "onnx"
                and self._loaded_device == target_dev
            ):
                return self._colorizer

            validate_weights("onnx")
            if on_status:
                label = "GPU (DirectML)" if target_dev == "dml" else "CPU"
                on_status(f"Loading ONNX colorization model on {label}...")

            self._colorizer = _OnnxColorizer(target_dev)
            self._loaded_device = target_dev
            self._loaded_backend = "onnx"
            return self._colorizer

        torch = _torch()
        if device in ("auto", "gpu"):
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device not in ("cuda", "cpu"):
            raise ValueError(f"Unsupported device '{device}'.")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU selected, but PyTorch CUDA is not available.")

        if (
            self._colorizer is not None
            and self._loaded_backend == "torch"
            and self._loaded_device == device
        ):
            return self._colorizer

        validate_weights("torch")
        if on_status:
            on_status(f"Loading colorization model on {device.upper()}...")

        if self._colorizer is not None:
            self._colorizer = None
            self._loaded_device = None
            self._loaded_backend = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if device == "cuda":
            torch.backends.cudnn.benchmark = True

        repo_str = str(REPO_DIR)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        # FFDNetDenoiser inside manga-colorization-v2 loads weights relative to cwd.
        prev_cwd = os.getcwd()
        try:
            os.chdir(REPO_DIR)
            from colorizator import MangaColorizator

            self._colorizer = MangaColorizator(
                device,
                generator_path=str(GENERATOR_PATH),
                extractor_path=str(EXTRACTOR_PATH),
            )
            self._loaded_device = device
            self._loaded_backend = "torch"
        finally:
            os.chdir(prev_cwd)

        return self._colorizer

    def colorize_pil(
        self,
        image: Image.Image,
        size: int,
        denoise: bool,
        denoise_sigma: int,
    ) -> Image.Image:
        if self._colorizer is None:
            raise RuntimeError("Model is not loaded.")
        if size % 32 != 0 or size <= 0:
            raise ValueError(f"Render size must be a positive multiple of 32 (got {size}).")

        if self._loaded_backend == "onnx":
            return self._colorizer.colorize_pil(image, size, denoise, denoise_sigma)

        np = _np()
        torch = _torch()
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        with torch.inference_mode():
            self._colorizer.set_image(
                arr,
                size=size,
                apply_denoise=denoise,
                denoise_sigma=denoise_sigma,
            )
            res = self._colorizer.colorize()
        out_u8 = (np.clip(res, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        return Image.fromarray(out_u8, mode="RGB")

    def _run_book_job(
        self,
        config: ColorizeConfig,
        cancel_event: threading.Event,
        on_event: Callable[[dict], None],
        emit_status: Callable[[str], None],
        started: float,
    ) -> Path | None:
        """Process a multi-page book/archive ('pdf' or 'cbz') into .pdf or .cbz."""
        output_is_cbz = config.output_path.suffix.lower() == ".cbz"
        config.output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = config.output_path.with_name(
            f"{config.output_path.stem}.tmp{'.cbz' if output_is_cbz else '.pdf'}"
        )
        comicinfo_bytes: bytes | None = None

        def iter_pages() -> tuple[int, Iterator[tuple[int, Image.Image]], Callable[[], None]]:
            if config.input_mode == "pdf":
                pymupdf = _pymupdf()
                in_doc = pymupdf.open(str(config.input_path))
                try:
                    page_indices = parse_page_range(config.page_range, len(in_doc))
                except Exception:
                    in_doc.close()
                    raise

                def _gen() -> Iterator[tuple[int, Image.Image]]:
                    for page_index in page_indices:
                        pix = in_doc[page_index].get_pixmap(
                            dpi=config.dpi, colorspace=pymupdf.csRGB, alpha=False
                        )
                        yield page_index + 1, pix.pil_image()

                return len(page_indices), _gen(), in_doc.close

            ext = config.input_path.suffix.lower()
            if ext in ZIP_ARCHIVE_EXTENSIONS:
                zf = zipfile.ZipFile(config.input_path, "r")
                try:
                    all_names = [
                        info.filename
                        for info in zf.infolist()
                        if not info.is_dir() and _is_archive_image_member(info.filename)
                    ]
                    all_names.sort(key=natural_sort_str_key)
                    if not all_names:
                        raise ValueError(f"No images found inside {config.input_path.name}")
                    for info in zf.infolist():
                        if not info.is_dir() and _is_comicinfo_member(info.filename):
                            nonlocal comicinfo_bytes
                            comicinfo_bytes = zf.read(info.filename)
                            break
                    page_indices = parse_page_range(config.page_range, len(all_names))
                except Exception:
                    zf.close()
                    raise

                def _gen() -> Iterator[tuple[int, Image.Image]]:
                    for page_index in page_indices:
                        with Image.open(io.BytesIO(zf.read(all_names[page_index]))) as im:
                            yield page_index + 1, im.convert("RGB")

                return len(page_indices), _gen(), zf.close

            if ext in TAR_ARCHIVE_EXTENSIONS:
                tf = tarfile.open(config.input_path, "r:*")
                try:
                    all_names = [
                        m.name
                        for m in tf.getmembers()
                        if m.isfile() and _is_archive_image_member(m.name)
                    ]
                    all_names.sort(key=natural_sort_str_key)
                    if not all_names:
                        raise ValueError(f"No images found inside {config.input_path.name}")
                    for m in tf.getmembers():
                        if m.isfile() and _is_comicinfo_member(m.name):
                            fobj = tf.extractfile(m.name)
                            if fobj is not None:
                                comicinfo_bytes = fobj.read()
                            break
                    page_indices = parse_page_range(config.page_range, len(all_names))
                except Exception:
                    tf.close()
                    raise

                def _gen() -> Iterator[tuple[int, Image.Image]]:
                    for page_index in page_indices:
                        fobj = tf.extractfile(all_names[page_index])
                        if fobj is None:
                            raise FileNotFoundError(all_names[page_index])
                        with Image.open(io.BytesIO(fobj.read())) as im:
                            yield page_index + 1, im.convert("RGB")

                return len(page_indices), _gen(), tf.close

            # External archive (.cbr / .cb7 / .rar / .7z)
            tmp_extract = Path(tempfile.mkdtemp(prefix="mc_extract_"))
            try:
                emit_status(f"Unpacking {config.input_path.name}...")
                imgs, c_bytes = _extract_external_archive(config.input_path, tmp_extract)
                if not imgs:
                    raise ValueError(f"No images found inside {config.input_path.name}")
                comicinfo_bytes = c_bytes
                page_indices = parse_page_range(config.page_range, len(imgs))
            except Exception:
                shutil.rmtree(tmp_extract, ignore_errors=True)
                raise

            def _gen() -> Iterator[tuple[int, Image.Image]]:
                for page_index in page_indices:
                    with Image.open(imgs[page_index]) as im:
                        yield page_index + 1, im.convert("RGB")

            return len(page_indices), _gen(), lambda: shutil.rmtree(tmp_extract, ignore_errors=True)

        total, page_iter, close_src = iter_pages()
        completed_ok = False
        try:
            if cancel_event.is_set():
                on_event({"type": "cancelled", "message": "Cancelled."})
                return None

            if output_is_cbz:
                with zipfile.ZipFile(tmp_out, "w", compression=zipfile.ZIP_STORED) as out_zf:
                    for idx, (page_num, orig) in enumerate(page_iter, start=1):
                        if cancel_event.is_set():
                            on_event(
                                {
                                    "type": "cancelled",
                                    "message": f"Cancelled at page {idx} of {total}.",
                                }
                            )
                            return None

                        emit_status(f"Colorizing page {page_num} ({idx}/{total})...")
                        colored = self.colorize_pil(
                            orig, config.size, config.denoise, config.denoise_sigma
                        )
                        out_zf.writestr(f"page_{idx:04d}.png", _pil_to_png_bytes(colored))

                        elapsed = time.monotonic() - started
                        on_event(
                            {
                                "type": "preview",
                                "original": orig,
                                "colored": colored,
                                "label": f"{config.input_path.name} · Page {page_num}",
                            }
                        )
                        on_event(
                            {
                                "type": "progress",
                                "current": idx,
                                "total": total,
                                "elapsed": elapsed,
                                "message": f"Page {idx} / {total}",
                            }
                        )

                    if comicinfo_bytes is not None:
                        out_zf.writestr(
                            "ComicInfo.xml",
                            comicinfo_bytes,
                            compress_type=zipfile.ZIP_DEFLATED,
                        )
                    emit_status("Saving CBZ...")
            else:
                pymupdf = _pymupdf()
                with pymupdf.open() as out_doc:
                    for idx, (page_num, orig) in enumerate(page_iter, start=1):
                        if cancel_event.is_set():
                            on_event(
                                {
                                    "type": "cancelled",
                                    "message": f"Cancelled at page {idx} of {total}.",
                                }
                            )
                            return None

                        emit_status(f"Colorizing page {page_num} ({idx}/{total})...")
                        colored = self.colorize_pil(
                            orig, config.size, config.denoise, config.denoise_sigma
                        )
                        png_bytes = _pil_to_png_bytes(colored)
                        out_page = out_doc.new_page(
                            width=colored.width, height=colored.height
                        )
                        out_page.insert_image(out_page.rect, stream=png_bytes)

                        elapsed = time.monotonic() - started
                        on_event(
                            {
                                "type": "preview",
                                "original": orig,
                                "colored": colored,
                                "label": f"{config.input_path.name} · Page {page_num}",
                            }
                        )
                        on_event(
                            {
                                "type": "progress",
                                "current": idx,
                                "total": total,
                                "elapsed": elapsed,
                                "message": f"Page {idx} / {total}",
                            }
                        )

                    emit_status("Saving PDF...")
                    out_doc.save(str(tmp_out), deflate=True, garbage=3)

            os.replace(tmp_out, config.output_path)
            completed_ok = True
        finally:
            close_src()
            if not completed_ok and tmp_out.exists():
                tmp_out.unlink(missing_ok=True)

        fmt_label = "CBZ" if output_is_cbz else "PDF"
        on_event(
            {
                "type": "done",
                "output_path": config.output_path,
                "message": f"Saved {total}-page {fmt_label} to {config.output_path.name}",
            }
        )
        return config.output_path

    def run_job(
        self,
        config: ColorizeConfig,
        cancel_event: threading.Event,
        on_event: Callable[[dict], None],
    ) -> Path | None:
        if config.size % 32 != 0 or config.size <= 0:
            raise ValueError(f"Size must be a positive multiple of 32 (got {config.size}).")
        if not (0 <= config.denoise_sigma <= 100):
            raise ValueError("Denoise strength must be between 0 and 100.")
        if not config.input_path.exists():
            raise FileNotFoundError(f"Input path not found: {config.input_path}")

        if config.input_mode in ("pdf", "cbz", "image"):
            if config.input_path.resolve() == config.output_path.resolve():
                raise ValueError("Output path cannot overwrite the input file.")

        def emit_status(msg: str) -> None:
            on_event({"type": "status", "message": msg})

        self.ensure_loaded(config.device, on_status=emit_status)
        started = time.monotonic()

        if config.input_mode == "image":
            if cancel_event.is_set():
                on_event({"type": "cancelled", "message": "Cancelled."})
                return None
            emit_status(f"Colorizing {config.input_path.name}...")
            with Image.open(config.input_path) as im:
                orig = im.convert("RGB")
            colored = self.colorize_pil(
                orig, config.size, config.denoise, config.denoise_sigma
            )
            config.output_path.parent.mkdir(parents=True, exist_ok=True)
            colored.save(config.output_path, format="PNG")
            elapsed = time.monotonic() - started
            on_event(
                {
                    "type": "preview",
                    "original": orig,
                    "colored": colored,
                    "label": config.input_path.name,
                }
            )
            on_event(
                {
                    "type": "progress",
                    "current": 1,
                    "total": 1,
                    "elapsed": elapsed,
                    "message": f"Completed 1 / 1 in {elapsed:.1f}s",
                }
            )
            on_event(
                {
                    "type": "done",
                    "output_path": config.output_path,
                    "message": f"Saved colored image to {config.output_path.name}",
                }
            )
            return config.output_path

        if config.input_mode in ("pdf", "cbz"):
            return self._run_book_job(
                config, cancel_event, on_event, emit_status, started
            )

        if config.input_mode == "folder":
            images = list_folder_images(config.input_path)
            if not images:
                raise ValueError(f"No images found in {config.input_path}")

            total = len(images)
            config.output_path.mkdir(parents=True, exist_ok=True)
            saved_pngs: list[Path] = []

            for idx, img_path in enumerate(images, start=1):
                if cancel_event.is_set():
                    on_event(
                        {
                            "type": "cancelled",
                            "message": f"Cancelled at image {idx} of {total}.",
                        }
                    )
                    return None

                emit_status(f"Colorizing {img_path.name} ({idx}/{total})...")
                with Image.open(img_path) as im:
                    orig = im.convert("RGB")
                colored = self.colorize_pil(
                    orig, config.size, config.denoise, config.denoise_sigma
                )
                out_png = config.output_path / f"{img_path.stem}.png"
                colored.save(out_png, format="PNG")
                saved_pngs.append(out_png)

                elapsed = time.monotonic() - started
                on_event(
                    {
                        "type": "preview",
                        "original": orig,
                        "colored": colored,
                        "label": img_path.name,
                    }
                )
                on_event(
                    {
                        "type": "progress",
                        "current": idx,
                        "total": total,
                        "elapsed": elapsed,
                        "message": f"Image {idx} / {total}",
                    }
                )

            if config.stitch_folder_pdf:
                if cancel_event.is_set():
                    on_event({"type": "cancelled", "message": "Cancelled before stitching PDF."})
                    return None
                emit_status("Stitching colored images into PDF...")
                stitched_pdf = config.output_path / f"{config.input_path.name}_colored.pdf"
                _stitch_pngs_to_pdf(saved_pngs, stitched_pdf)

            on_event(
                {
                    "type": "done",
                    "output_path": config.output_path,
                    "message": f"Saved {total} colored images to {config.output_path.name}",
                }
            )
            return config.output_path

        raise ValueError(f"Unsupported input mode: {config.input_mode}")

    def run_batch(
        self,
        configs: list[ColorizeConfig],
        cancel_event: threading.Event,
        on_event: Callable[[dict], None],
        skip_completed: bool = True,
    ) -> dict:
        """Process multiple ColorizeConfig items sequentially with optional resumable skip."""
        if not configs:
            raise ValueError("Queue is empty.")

        batch_started = time.monotonic()
        completed = 0
        skipped = 0
        failed = 0
        cancelled = False
        last_output: Path | None = None
        total_items = len(configs)

        on_event({"type": "batch_start", "total_items": total_items})

        for idx, cfg in enumerate(configs):
            if cancel_event.is_set():
                cancelled = True
                break

            try:
                if skip_completed:
                    done, reason = is_complete_output(cfg)
                    if done:
                        skipped += 1
                        last_output = cfg.output_path
                        on_event(
                            {
                                "type": "item_skipped",
                                "item_index": idx,
                                "total_items": total_items,
                                "name": cfg.input_path.name,
                                "output_path": cfg.output_path,
                                "reason": reason,
                            }
                        )
                        continue

                on_event(
                    {
                        "type": "item_start",
                        "item_index": idx,
                        "total_items": total_items,
                        "name": cfg.input_path.name,
                    }
                )

                def forward_event(
                    ev: dict,
                    _idx: int = idx,
                    _total: int = total_items,
                ) -> None:
                    copied = dict(ev)
                    copied["item_index"] = _idx
                    copied["total_items"] = _total
                    etype = copied.get("type")
                    if etype == "done":
                        copied["type"] = "item_done"
                    elif etype == "cancelled":
                        copied["type"] = "item_cancelled"
                    on_event(copied)

                res = self.run_job(cfg, cancel_event, forward_event)
                if res is None:
                    cancelled = True
                    break
                completed += 1
                last_output = res
            except Exception as exc:
                on_event(
                    {
                        "type": "item_error",
                        "item_index": idx,
                        "total_items": total_items,
                        "name": cfg.input_path.name,
                        "message": str(exc),
                    }
                )
                is_fatal = (
                    isinstance(exc, FileNotFoundError)
                    and "Missing required model weights" in str(exc)
                ) or (isinstance(exc, RuntimeError) and "CUDA" in str(exc))
                if is_fatal or total_items == 1:
                    raise
                failed += 1
            finally:
                if "torch" in sys.modules:
                    torch = _torch()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        elapsed = time.monotonic() - batch_started
        summary = {
            "completed": completed,
            "skipped": skipped,
            "failed": failed,
            "cancelled": cancelled,
            "total": total_items,
            "elapsed": elapsed,
            "last_output": last_output,
        }
        event_type = "batch_cancelled" if cancelled else "batch_done"
        on_event({"type": event_type, **summary})
        return summary
