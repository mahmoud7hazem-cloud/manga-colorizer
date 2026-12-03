from __future__ import annotations

import argparse
import ctypes
import http.cookies
import io
import json
import os
import queue
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image

from colorize_pipeline import (
    ARCHIVE_EXTENSIONS,
    BUNDLE_DIR,
    DOCUMENT_EXTENSIONS,
    IMAGE_EXTENSIONS,
    ROOT_DIR,
    SUPPORTED_FILE_EXTENSIONS,
    VALID_DPIS,
    VALID_SIZES,
    ColorizeConfig,
    ColorizerEngine,
    default_output_path,
    detect_device_info,
    infer_input_mode,
    inspect_input,
    list_folder_images,
    natural_sort_key,
    quick_inspect_input,
)

UI_DIR = BUNDLE_DIR / "ui"
MAX_UPLOAD_BYTES = 512 * 1024 * 1024  # 512 MB cap for drag-and-drop uploads
ALLOWED_UPLOAD_EXTS = SUPPORTED_FILE_EXTENSIONS


@dataclass
class QueueItem:
    id: str
    input_path: Path
    input_mode: str
    output_path: Path
    meta: str
    status: str = "Ready"
    status_kind: str = "ready"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.input_path.name,
            "input_path": str(self.input_path),
            "input_mode": self.input_mode,
            "output_path": str(self.output_path),
            "meta": self.meta,
            "status": self.status,
            "status_kind": self.status_kind,
        }


def _unique_output_in_dir(
    target_dir: Path,
    item: QueueItem,
    used_paths: set[Path],
    output_format: str = "auto",
) -> Path:
    base_name = default_output_path(
        item.input_path, item.input_mode, output_format=output_format
    ).name
    if item.input_mode == "folder":
        base_name = f"{item.input_path.name}_colored"
    candidate = target_dir / base_name
    if candidate.resolve() not in used_paths:
        return candidate

    stem = Path(base_name).stem
    suffix = Path(base_name).suffix
    counter = 2
    while True:
        alt = target_dir / f"{stem}_{counter}{suffix}"
        if alt.resolve() not in used_paths:
            return alt
        counter += 1


def _encode_preview_png(image: Image.Image, max_dim: int = 1400) -> bytes:
    img = image.convert("RGB")
    if img.width > max_dim or img.height > max_dim:
        img = img.copy()
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours:d}:{mins:02d}:{secs:02d}"
    return f"{mins:d}:{secs:02d}"


class AppController:
    """Thread-safe state, queue, boot lifecycle, and batch runner for the web UI."""

    def __init__(
        self,
        session_token: str | None = None,
        auto_boot: bool = True,
    ) -> None:
        self.session_token = session_token or secrets.token_urlsafe(24)
        self.engine = ColorizerEngine()
        self._lock = threading.RLock()
        self._picker_lock = threading.Lock()
        self._sub_lock = threading.Lock()
        self._subscribers: list[queue.Queue[tuple[str, dict[str, Any]]]] = []

        self.shutdown_event = threading.Event()
        self.cancel_event = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self.is_running = False
        self._booting = False

        self.upload_dir = Path(tempfile.mkdtemp(prefix="manga_colorizer_uploads_"))
        self.queue_items: list[QueueItem] = []
        self._item_seq = 0
        self.selected_id: str | None = None
        self.batch_output_dir: str = ""
        self.last_output_path: Path | None = None
        self.known_output_paths: set[Path] = set()

        self.settings: dict[str, Any] = {
            "quality_size": 768,
            "skip_completed": True,
            "device": "auto",
            "dpi": 150,
            "denoise": True,
            "denoise_sigma": 25,
            "page_range": "",
            "stitch_folder_pdf": False,
            "output_format": "auto",
        }

        self.boot: dict[str, Any] = {
            "phase": "checking_gpu",
            "gpu_status": "running",
            "gpu_label": "Checking graphics card...",
            "model_status": "waiting",
            "model_label": "Waiting for hardware check...",
            "has_cuda": None,
            "device_name": "",
            "error": None,
        }

        self.batch_progress: dict[str, Any] = {
            "percent": 0.0,
            "label": "Ready",
            "completed": 0,
            "skipped": 0,
            "failed": 0,
            "total": 0,
        }
        self.item_progress: dict[str, Any] = {
            "percent": 0.0,
            "label": "Ready to colorize.",
            "done_summary": "",
        }

        self._orig_png: bytes | None = None
        self._colored_png: bytes | None = None
        self._preview_version = 0
        self._preview_caption = ""
        self._last_preview_emit = 0.0

        if auto_boot:
            self.start_boot()

    def cleanup(self) -> None:
        self.cancel_event.set()
        shutil.rmtree(self.upload_dir, ignore_errors=True)

    # --- Pub/Sub for SSE ---

    def subscribe(self) -> queue.Queue[tuple[str, dict[str, Any]]]:
        q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue(maxsize=128)
        with self._sub_lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[tuple[str, dict[str, Any]]]) -> None:
        with self._sub_lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def subscriber_count(self) -> int:
        with self._sub_lock:
            return len(self._subscribers)

    def request_deferred_shutdown(self, delay: float = 1.5) -> None:
        """Shut down only if no SSE client reconnects within delay (protects page reload)."""
        def _check() -> None:
            if not self.is_running and self.subscriber_count() == 0:
                self.shutdown_event.set()

        timer = threading.Timer(delay, _check)
        timer.daemon = True
        timer.start()

    def _broadcast(self, event_name: str, data: dict[str, Any]) -> None:
        with self._sub_lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait((event_name, data))
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait((event_name, data))
                except queue.Empty:
                    pass

    # --- Boot Sequence ---

    def start_boot(self) -> None:
        with self._lock:
            if self._booting:
                return
            self._booting = True
            self.boot = {
                "phase": "checking_gpu",
                "gpu_status": "running",
                "gpu_label": "Checking graphics card...",
                "model_status": "waiting",
                "model_label": "Waiting for hardware check...",
                "has_cuda": None,
                "device_name": "",
                "error": None,
            }
            boot_snap = dict(self.boot)
        self._broadcast("boot", boot_snap)

        def _boot_worker() -> None:
            try:
                has_cuda, dev_name = detect_device_info()
                with self._lock:
                    self.boot.update(
                        {
                            "phase": "loading_model",
                            "gpu_status": "done",
                            "gpu_label": (
                                f"{dev_name} ready"
                                if has_cuda
                                else "CPU mode (no CUDA GPU detected)"
                            ),
                            "model_status": "running",
                            "model_label": "Loading AI colorizer model...",
                            "has_cuda": has_cuda,
                            "device_name": dev_name,
                        }
                    )
                    snap = dict(self.boot)
                self._broadcast("boot", snap)

                target_device = "cuda" if has_cuda else "cpu"
                self.engine.ensure_loaded(target_device)

                with self._lock:
                    self.boot.update(
                        {
                            "phase": "ready",
                            "model_status": "done",
                            "model_label": "Colorizer ready",
                            "error": None,
                        }
                    )
                    snap = dict(self.boot)
                self._broadcast("boot", snap)
            except Exception as exc:
                with self._lock:
                    self.boot.update(
                        {
                            "phase": "error",
                            "model_status": "error",
                            "model_label": "Could not load colorizer model",
                            "error": str(exc),
                        }
                    )
                    snap = dict(self.boot)
                self._broadcast("boot", snap)
            finally:
                with self._lock:
                    self._booting = False

        threading.Thread(target=_boot_worker, daemon=True).start()

    # --- State Snapshot ---

    def get_state_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "boot": dict(self.boot),
                "is_running": self.is_running,
                "settings": dict(self.settings),
                "queue": [it.to_dict() for it in self.queue_items],
                "selected_id": self.selected_id,
                "batch_output_dir": self.batch_output_dir,
                "last_output": str(self.last_output_path) if self.last_output_path else None,
                "last_output_exists": bool(
                    self.last_output_path and self.last_output_path.exists()
                ),
                "preview": {
                    "version": self._preview_version,
                    "has_original": self._orig_png is not None,
                    "has_colored": self._colored_png is not None,
                    "caption": self._preview_caption,
                },
                "batch_progress": dict(self.batch_progress),
                "item_progress": dict(self.item_progress),
            }

    def get_preview_bytes(self, kind: str) -> bytes | None:
        with self._lock:
            if kind == "original":
                return self._orig_png
            if kind == "colored":
                return self._colored_png
            return None

    # --- Queue & Preview Operations ---

    def _find_item_locked(self, item_id: str | None) -> QueueItem | None:
        if not item_id:
            return None
        for item in self.queue_items:
            if item.id == item_id:
                return item
        return None

    def _emit_queue_locked(self) -> None:
        payload = {
            "queue": [it.to_dict() for it in self.queue_items],
            "selected_id": self.selected_id,
            "batch_output_dir": self.batch_output_dir,
        }
        self._broadcast("queue", payload)

    def _load_preview_for_item(self, item: QueueItem) -> None:
        try:
            summary, orig_img = inspect_input(item.input_path, item.input_mode)
        except Exception as exc:
            with self._lock:
                self._orig_png = None
                self._colored_png = None
                self._preview_version += 1
                self._preview_caption = f"{item.input_path.name} ({exc})"
                preview_meta = {
                    "version": self._preview_version,
                    "has_original": False,
                    "has_colored": False,
                    "caption": self._preview_caption,
                }
            self._broadcast("preview", preview_meta)
            return

        orig_bytes = _encode_preview_png(orig_img) if orig_img is not None else None
        colored_bytes: bytes | None = None

        # Show existing colored output if already generated for Before/After comparison.
        try:
            if item.input_mode == "image" and item.output_path.is_file():
                with Image.open(item.output_path) as im:
                    colored_bytes = _encode_preview_png(im)
            elif item.input_mode in ("pdf", "cbz") and item.output_path.is_file():
                out_mode = infer_input_mode(item.output_path)
                _, col_img = inspect_input(item.output_path, out_mode)
                if col_img is not None:
                    colored_bytes = _encode_preview_png(col_img)
            elif item.input_mode == "folder" and item.output_path.is_dir():
                in_imgs = list_folder_images(item.input_path)
                if in_imgs:
                    first_out = item.output_path / f"{in_imgs[0].stem}.png"
                    if first_out.is_file():
                        with Image.open(first_out) as im:
                            colored_bytes = _encode_preview_png(im)
        except Exception:
            colored_bytes = None

        with self._lock:
            self._orig_png = orig_bytes
            self._colored_png = colored_bytes
            self._preview_version += 1
            self._preview_caption = f"{item.input_path.name} · {summary}"
            preview_meta = {
                "version": self._preview_version,
                "has_original": orig_bytes is not None,
                "has_colored": colored_bytes is not None,
                "caption": self._preview_caption,
            }
        self._broadcast("preview", preview_meta)

    def add_paths(
        self, paths: list[Path], explicit_mode: str | None = None
    ) -> dict[str, Any]:
        added_items: list[QueueItem] = []
        skipped_errors: list[str] = []

        with self._lock:
            if self.is_running:
                raise RuntimeError("Cannot modify queue while colorization is running.")
            existing = {it.input_path.resolve() for it in self.queue_items}
            used_outputs = {it.output_path.resolve() for it in self.queue_items}

            for raw_path in sorted(paths, key=natural_sort_key):
                path = Path(raw_path)
                if not path.exists():
                    skipped_errors.append(f"{path.name}: file not found")
                    continue
                resolved = path.resolve()
                if resolved in existing:
                    continue
                mode = explicit_mode or infer_input_mode(path)
                try:
                    meta = quick_inspect_input(path, mode)
                except Exception as exc:
                    skipped_errors.append(f"{path.name}: {exc}")
                    continue

                self._item_seq += 1
                item_id = f"q_{self._item_seq}"
                out_fmt = self.settings["output_format"]
                temp_item = QueueItem(
                    id=item_id,
                    input_path=path,
                    input_mode=mode,
                    output_path=default_output_path(path, mode, output_format=out_fmt),
                    meta=meta,
                )
                if self.batch_output_dir:
                    temp_item.output_path = _unique_output_in_dir(
                        Path(self.batch_output_dir),
                        temp_item,
                        used_outputs,
                        output_format=out_fmt,
                    )
                used_outputs.add(temp_item.output_path.resolve())
                self.known_output_paths.add(temp_item.output_path.resolve())
                self.queue_items.append(temp_item)
                existing.add(resolved)
                added_items.append(temp_item)

            need_preview: QueueItem | None = None
            if added_items and self.selected_id is None:
                self.selected_id = added_items[0].id
                need_preview = added_items[0]

            if added_items:
                self._emit_queue_locked()

        if need_preview is not None:
            self._load_preview_for_item(need_preview)

        return {
            "added": len(added_items),
            "errors": skipped_errors,
            "queue": [it.to_dict() for it in self.queue_items],
        }

    def select_item(self, item_id: str) -> dict[str, Any]:
        with self._lock:
            item = self._find_item_locked(item_id)
            if item is None:
                raise KeyError("Queue item not found.")
            self.selected_id = item.id
            running = self.is_running
            self._emit_queue_locked()

        if not running:
            self._load_preview_for_item(item)
        return item.to_dict()

    def move_item(self, item_id: str, delta: int) -> list[dict[str, Any]]:
        if delta not in (-1, 1):
            raise ValueError("delta must be -1 or 1.")
        with self._lock:
            if self.is_running:
                raise RuntimeError("Cannot reorder queue while running.")
            idx = next((i for i, it in enumerate(self.queue_items) if it.id == item_id), -1)
            new_idx = idx + delta
            if idx >= 0 and 0 <= new_idx < len(self.queue_items):
                self.queue_items[idx], self.queue_items[new_idx] = (
                    self.queue_items[new_idx],
                    self.queue_items[idx],
                )
                self._emit_queue_locked()
            return [it.to_dict() for it in self.queue_items]

    def remove_item(self, item_id: str) -> dict[str, Any]:
        next_preview: QueueItem | None = None
        cleared = False
        with self._lock:
            if self.is_running:
                raise RuntimeError("Cannot modify queue while running.")
            self.queue_items = [it for it in self.queue_items if it.id != item_id]
            if self.selected_id == item_id:
                self.selected_id = self.queue_items[0].id if self.queue_items else None
                next_preview = self._find_item_locked(self.selected_id)
                if next_preview is None:
                    self._orig_png = None
                    self._colored_png = None
                    self._preview_version += 1
                    self._preview_caption = ""
                    cleared = True
            self._emit_queue_locked()

        if next_preview is not None:
            self._load_preview_for_item(next_preview)
        elif cleared:
            self._broadcast(
                "preview",
                {
                    "version": self._preview_version,
                    "has_original": False,
                    "has_colored": False,
                    "caption": "",
                },
            )
        return self.get_state_snapshot()

    def clear_queue(self) -> dict[str, Any]:
        with self._lock:
            if self.is_running:
                raise RuntimeError("Cannot clear queue while running.")
            self.queue_items.clear()
            self.selected_id = None
            self._orig_png = None
            self._colored_png = None
            self._preview_version += 1
            self._preview_caption = ""
            self.batch_progress = {
                "percent": 0.0,
                "label": "Ready",
                "completed": 0,
                "skipped": 0,
                "failed": 0,
                "total": 0,
            }
            self.item_progress = {
                "percent": 0.0,
                "label": "Ready to colorize.",
                "done_summary": "",
            }
            self._emit_queue_locked()
        self._broadcast(
            "preview",
            {
                "version": self._preview_version,
                "has_original": False,
                "has_colored": False,
                "caption": "",
            },
        )
        return self.get_state_snapshot()

    def set_output_directory(self, dir_str: str) -> dict[str, Any]:
        cleaned = dir_str.strip()
        with self._lock:
            if self.is_running:
                raise RuntimeError("Cannot change output folder while running.")
            out_fmt = self.settings["output_format"]
            if not cleaned:
                self.batch_output_dir = ""
                for it in self.queue_items:
                    it.output_path = default_output_path(
                        it.input_path, it.input_mode, output_format=out_fmt
                    )
                    self.known_output_paths.add(it.output_path.resolve())
            else:
                target = Path(cleaned)
                target.mkdir(parents=True, exist_ok=True)
                self.batch_output_dir = str(target)
                used: set[Path] = set()
                for it in self.queue_items:
                    out = _unique_output_in_dir(
                        target, it, used, output_format=out_fmt
                    )
                    it.output_path = out
                    used.add(out.resolve())
                    self.known_output_paths.add(out.resolve())
            self._emit_queue_locked()
            return {
                "batch_output_dir": self.batch_output_dir,
                "queue": [it.to_dict() for it in self.queue_items],
            }

    def set_output_format(self, fmt: str) -> dict[str, Any]:
        if fmt not in ("auto", "pdf", "cbz"):
            raise ValueError("Output format must be 'auto', 'pdf', or 'cbz'.")
        with self._lock:
            if self.is_running:
                raise RuntimeError("Cannot change output format while running.")
            self.settings["output_format"] = fmt
            if self.batch_output_dir:
                target = Path(self.batch_output_dir)
                used: set[Path] = set()
                for it in self.queue_items:
                    out = _unique_output_in_dir(target, it, used, output_format=fmt)
                    it.output_path = out
                    used.add(out.resolve())
                    self.known_output_paths.add(out.resolve())
            else:
                for it in self.queue_items:
                    it.output_path = default_output_path(
                        it.input_path, it.input_mode, output_format=fmt
                    )
                    self.known_output_paths.add(it.output_path.resolve())
            self._emit_queue_locked()
            return {
                "output_format": fmt,
                "queue": [it.to_dict() for it in self.queue_items],
            }

    # --- Settings & Execution ---

    def _validate_settings(self, raw: dict[str, Any] | None) -> dict[str, Any]:
        merged = dict(self.settings)
        if raw:
            merged.update(raw)

        size = int(merged.get("quality_size", 768))
        if size not in VALID_SIZES:
            raise ValueError(f"Quality size must be one of {VALID_SIZES}.")

        dpi = int(merged.get("dpi", 150))
        if dpi not in VALID_DPIS:
            raise ValueError(f"PDF sharpness (DPI) must be one of {VALID_DPIS}.")

        sigma = int(merged.get("denoise_sigma", 25))
        if not (0 <= sigma <= 100):
            raise ValueError("Noise cleanup strength must be between 0 and 100.")

        device = str(merged.get("device", "auto"))
        if device not in ("auto", "cuda", "cpu"):
            raise ValueError("Device must be 'auto', 'cuda', or 'cpu'.")

        out_fmt = str(merged.get("output_format", "auto"))
        if out_fmt not in ("auto", "pdf", "cbz"):
            raise ValueError("Output format must be 'auto', 'pdf', or 'cbz'.")

        return {
            "quality_size": size,
            "skip_completed": bool(merged.get("skip_completed", True)),
            "device": device,
            "dpi": dpi,
            "denoise": bool(merged.get("denoise", True)),
            "denoise_sigma": sigma,
            "page_range": str(merged.get("page_range", "")).strip(),
            "stitch_folder_pdf": bool(merged.get("stitch_folder_pdf", False)),
            "output_format": out_fmt,
        }

    def start_job(self, raw_settings: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            if self.is_running:
                raise RuntimeError("A colorization job is already running.")
            if not self.queue_items:
                raise ValueError("Add at least one manga file or folder first.")

            validated = self._validate_settings(raw_settings)
            self.settings = validated

            configs: list[ColorizeConfig] = []
            for it in self.queue_items:
                it.status = "Waiting"
                it.status_kind = "ready"
                out_path = it.output_path
                if it.input_mode in ("pdf", "cbz"):
                    expected_ext = (
                        ".cbz"
                        if validated["output_format"] == "cbz"
                        else (
                            ".pdf"
                            if validated["output_format"] == "pdf"
                            else (".cbz" if it.input_mode == "cbz" else ".pdf")
                        )
                    )
                    if out_path.suffix.lower() != expected_ext:
                        out_path = out_path.with_suffix(expected_ext)
                        it.output_path = out_path
                self.known_output_paths.add(out_path.resolve())
                configs.append(
                    ColorizeConfig(
                        input_path=it.input_path,
                        input_mode=it.input_mode,
                        output_path=out_path,
                        device=validated["device"],
                        size=validated["quality_size"],
                        denoise=validated["denoise"],
                        denoise_sigma=validated["denoise_sigma"],
                        dpi=validated["dpi"],
                        page_range=(
                            validated["page_range"]
                            if it.input_mode in ("pdf", "cbz")
                            else ""
                        ),
                        stitch_folder_pdf=validated["stitch_folder_pdf"],
                        output_format=validated["output_format"],
                    )
                )

            self.cancel_event.clear()
            self.is_running = True
            self.batch_progress = {
                "percent": 0.0,
                "label": f"Starting {len(configs)} file(s)...",
                "completed": 0,
                "skipped": 0,
                "failed": 0,
                "total": len(configs),
            }
            self.item_progress = {
                "percent": 0.0,
                "label": "Preparing...",
                "done_summary": "",
            }
            self._emit_queue_locked()

        skip_completed = validated["skip_completed"]
        self.worker_thread = threading.Thread(
            target=self._run_worker,
            args=(configs, skip_completed),
            daemon=True,
        )
        self.worker_thread.start()
        return {"started": True, "count": len(configs)}

    def stop_job(self) -> dict[str, Any]:
        with self._lock:
            if not self.is_running:
                return {"stopping": False}
            self.cancel_event.set()
            self.item_progress["label"] = "Stopping cleanly after current page..."
        self._broadcast("status", {"message": "Stopping cleanly after current page..."})
        return {"stopping": True}

    def _run_worker(self, configs: list[ColorizeConfig], skip_completed: bool) -> None:
        try:
            self.engine.run_batch(
                configs,
                self.cancel_event,
                self._handle_engine_event,
                skip_completed=skip_completed,
            )
        except Exception as exc:
            with self._lock:
                self.is_running = False
                self.item_progress["label"] = f"Error: {exc}"
                self._emit_queue_locked()
            self._broadcast("error", {"message": str(exc)})

    def _handle_engine_event(self, ev: dict[str, Any]) -> None:
        kind = ev.get("type")

        if kind == "batch_start":
            total_items = max(1, int(ev.get("total_items", 1)))
            with self._lock:
                self.batch_progress = {
                    "percent": 0.0,
                    "label": f"File 0 of {total_items}",
                    "completed": 0,
                    "skipped": 0,
                    "failed": 0,
                    "total": total_items,
                }
            self._broadcast("batch_start", dict(self.batch_progress))
            return

        if kind == "item_start":
            idx = int(ev.get("item_index", 0))
            total_items = max(1, int(ev.get("total_items", 1)))
            name = str(ev.get("name", ""))
            with self._lock:
                if 0 <= idx < len(self.queue_items):
                    self.queue_items[idx].status = "0%"
                    self.queue_items[idx].status_kind = "running"
                    self.selected_id = self.queue_items[idx].id
                self.batch_progress["label"] = f"File {idx + 1} of {total_items} · {name}"
                self.item_progress = {"percent": 0.0, "label": f"Starting {name}...", "done_summary": ""}
                self._emit_queue_locked()
            self._broadcast("item_start", {"item_index": idx, "total_items": total_items, "name": name})
            return

        if kind == "item_skipped":
            idx = int(ev.get("item_index", 0))
            total_items = max(1, int(ev.get("total_items", 1)))
            out_path = ev.get("output_path")
            with self._lock:
                if 0 <= idx < len(self.queue_items):
                    self.queue_items[idx].status = "Already done"
                    self.queue_items[idx].status_kind = "skipped"
                if out_path is not None:
                    self.last_output_path = Path(out_path)
                    self.known_output_paths.add(self.last_output_path.resolve())
                self.batch_progress["skipped"] += 1
                self.batch_progress["percent"] = ((idx + 1) / total_items) * 100.0
                self.batch_progress["label"] = f"Skipped {ev.get('name', '')} (already colored)"
                self._emit_queue_locked()
            self._broadcast("batch_progress", dict(self.batch_progress))
            return

        if kind == "preview":
            now = time.monotonic()
            # Throttle preview PNG encoding slightly when GPU runs super fast, always keep final page.
            orig_bytes = _encode_preview_png(ev["original"])
            colored_bytes = _encode_preview_png(ev["colored"])
            with self._lock:
                self._orig_png = orig_bytes
                self._colored_png = colored_bytes
                self._preview_version += 1
                self._preview_caption = str(ev.get("label", ""))
                self._last_preview_emit = now
                preview_meta = {
                    "version": self._preview_version,
                    "has_original": True,
                    "has_colored": True,
                    "caption": self._preview_caption,
                }
            self._broadcast("preview", preview_meta)
            return

        if kind == "progress":
            current = int(ev["current"])
            total = max(1, int(ev["total"]))
            elapsed = float(ev["elapsed"])
            pct = (current / total) * 100.0
            eta_str = ""
            if 0 < current < total:
                eta = (elapsed / current) * (total - current)
                eta_str = f" · About {_format_duration(eta)} left"
            label = f"{ev['message']} ({pct:.0f}% · {_format_duration(elapsed)} elapsed{eta_str})"
            idx = ev.get("item_index")
            total_items = max(1, int(ev.get("total_items", 1)))

            with self._lock:
                self.item_progress["percent"] = pct
                self.item_progress["label"] = label
                if idx is not None and 0 <= int(idx) < len(self.queue_items):
                    self.queue_items[int(idx)].status = f"{pct:.0f}%"
                    self.queue_items[int(idx)].status_kind = "running"
                    overall = ((int(idx) + (current / total)) / total_items) * 100.0
                    self.batch_progress["percent"] = overall
                self._emit_queue_locked()

            self._broadcast(
                "progress",
                {
                    "item_percent": pct,
                    "item_label": label,
                    "batch_percent": self.batch_progress["percent"],
                    "batch_label": self.batch_progress["label"],
                },
            )
            return

        if kind == "status":
            msg = str(ev.get("message", ""))
            with self._lock:
                self.item_progress["label"] = msg
            self._broadcast("status", {"message": msg})
            return

        if kind == "item_done":
            idx = int(ev.get("item_index", 0))
            total_items = max(1, int(ev.get("total_items", 1)))
            out_path = ev.get("output_path")
            with self._lock:
                if 0 <= idx < len(self.queue_items):
                    self.queue_items[idx].status = "Done"
                    self.queue_items[idx].status_kind = "done"
                if out_path is not None:
                    self.last_output_path = Path(out_path)
                    self.known_output_paths.add(self.last_output_path.resolve())
                self.batch_progress["completed"] += 1
                self.batch_progress["percent"] = ((idx + 1) / total_items) * 100.0
                self.item_progress["percent"] = 100.0
                self.item_progress["label"] = str(ev.get("message", "Done."))
                self._emit_queue_locked()
            self._broadcast("batch_progress", dict(self.batch_progress))
            return

        if kind == "item_cancelled":
            idx = ev.get("item_index")
            with self._lock:
                if idx is not None and 0 <= int(idx) < len(self.queue_items):
                    self.queue_items[int(idx)].status = "Stopped"
                    self.queue_items[int(idx)].status_kind = "cancelled"
                self._emit_queue_locked()
            return

        if kind == "item_error":
            idx = int(ev.get("item_index", 0))
            total_items = max(1, int(ev.get("total_items", 1)))
            with self._lock:
                if 0 <= idx < len(self.queue_items):
                    self.queue_items[idx].status = "Failed"
                    self.queue_items[idx].status_kind = "error"
                self.batch_progress["failed"] += 1
                self.batch_progress["percent"] = ((idx + 1) / total_items) * 100.0
                self._emit_queue_locked()
            self._broadcast(
                "item_error",
                {"name": ev.get("name", ""), "message": ev.get("message", "")},
            )
            return

        if kind in ("batch_done", "batch_cancelled"):
            cancelled = kind == "batch_cancelled"
            completed = int(ev.get("completed", 0))
            skipped = int(ev.get("skipped", 0))
            failed = int(ev.get("failed", 0))
            elapsed = _format_duration(float(ev.get("elapsed", 0.0)))
            last_out = ev.get("last_output")

            with self._lock:
                self.is_running = False
                if cancelled:
                    for it in self.queue_items:
                        if it.status == "Waiting":
                            it.status = "Stopped"
                            it.status_kind = "cancelled"
                    summary = "Stopped. You can resume later — completed files will be skipped."
                else:
                    parts = [f"{completed} colored"]
                    if skipped:
                        parts.append(f"{skipped} already done")
                    if failed:
                        parts.append(f"{failed} failed")
                    summary = f"Finished ({', '.join(parts)}) in {elapsed}"

                if last_out is not None:
                    self.last_output_path = Path(last_out)
                    self.known_output_paths.add(self.last_output_path.resolve())

                self.batch_progress.update(
                    {
                        "percent": 100.0 if not cancelled else self.batch_progress["percent"],
                        "label": summary,
                        "completed": completed,
                        "skipped": skipped,
                        "failed": failed,
                    }
                )
                self.item_progress = {
                    "percent": 100.0 if not cancelled else self.item_progress["percent"],
                    "label": summary,
                    "done_summary": summary,
                }
                self._emit_queue_locked()

            self._broadcast(
                kind,
                {
                    "summary": summary,
                    "completed": completed,
                    "skipped": skipped,
                    "failed": failed,
                    "cancelled": cancelled,
                    "last_output": str(self.last_output_path) if self.last_output_path else None,
                    "last_output_exists": bool(
                        self.last_output_path and self.last_output_path.exists()
                    ),
                },
            )

    # --- Native Windows File/Folder Pickers ---

    def _run_tk_dialog(self, fn):
        with self._picker_lock:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            try:
                root.attributes("-topmost", True)
            except Exception:
                pass
            root.update()
            try:
                return fn(filedialog)
            finally:
                root.destroy()

    def pick_files(self) -> dict[str, Any]:
        selected = self._run_tk_dialog(
            lambda fd: fd.askopenfilenames(
                title="Select Manga Files (PDF, CBZ, CBR, EPUB, Images)",
                initialdir=str(ROOT_DIR),
                filetypes=[
                    (
                        "All Manga Files",
                        "*.pdf *.cbz *.cbr *.cb7 *.cbt *.zip *.epub *.xps "
                        "*.png *.jpg *.jpeg *.jfif *.webp *.bmp *.tif *.tiff *.gif *.avif *.jp2",
                    ),
                    ("Comic Archives (CBZ, CBR, CB7, CBT, ZIP)", "*.cbz *.cbr *.cb7 *.cbt *.zip"),
                    ("PDF, EPUB & XPS", "*.pdf *.epub *.xps"),
                    (
                        "Image Files",
                        "*.png *.jpg *.jpeg *.jfif *.webp *.bmp *.tif *.tiff *.gif *.avif *.jp2",
                    ),
                    ("All files", "*.*"),
                ],
            )
        )
        if not selected:
            return {"added": 0, "cancelled": True}
        return self.add_paths([Path(p) for p in selected])

    def pick_folder(self) -> dict[str, Any]:
        folder = self._run_tk_dialog(
            lambda fd: fd.askdirectory(
                title="Select Folder of Manga Pages, PDFs, or CBZs",
                initialdir=str(ROOT_DIR),
            )
        )
        if not folder:
            return {"added": 0, "cancelled": True}

        folder_path = Path(folder)
        if list_folder_images(folder_path):
            return self.add_paths([folder_path], explicit_mode="folder")

        book_exts = DOCUMENT_EXTENSIONS | ARCHIVE_EXTENSIONS
        books = sorted(
            (p for p in folder_path.iterdir() if p.is_file() and p.suffix.lower() in book_exts),
            key=natural_sort_key,
        )
        if books:
            return self.add_paths(books)

        return {
            "added": 0,
            "message": "No supported manga archives, PDFs, or images found in that folder.",
        }

    def pick_output_directory(self) -> dict[str, Any]:
        folder = self._run_tk_dialog(
            lambda fd: fd.askdirectory(
                title="Choose Output Folder for All Queued Files",
                initialdir=str(ROOT_DIR),
            )
        )
        if not folder:
            return {"cancelled": True}
        return self.set_output_directory(folder)

    # --- Safe OS File Actions ---

    def _validated_last_output(self) -> Path:
        with self._lock:
            target = self.last_output_path
            known = set(self.known_output_paths)
        if target is None or not target.exists():
            raise FileNotFoundError("No finished output file exists yet.")
        if target.resolve() not in known:
            raise PermissionError("Target output path is not owned by this session.")
        return target

    def open_last_output(self) -> None:
        target = self._validated_last_output()
        if sys.platform == "win32":
            os.startfile(str(target))
        else:
            subprocess.Popen(["xdg-open", str(target)])

    def show_last_output_folder(self) -> None:
        target = self._validated_last_output()
        if sys.platform == "win32":
            if target.is_dir():
                os.startfile(str(target))
            else:
                subprocess.Popen(["explorer", f"/select,{target}"])
        else:
            folder = target if target.is_dir() else target.parent
            subprocess.Popen(["xdg-open", str(folder)])


class MangaHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], controller: AppController) -> None:
        self.controller = controller
        super().__init__(server_address, MangaRequestHandler)


class MangaRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console/pythonw quiet during normal operation.
        return

    @property
    def controller(self) -> AppController:
        return self.server.controller  # type: ignore[attr-defined]

    def _parsed_url(self) -> urllib.parse.ParseResult:
        return urllib.parse.urlparse(self.path)

    def _query_token(self, parsed: urllib.parse.ParseResult) -> str | None:
        params = urllib.parse.parse_qs(parsed.query)
        vals = params.get("token")
        return vals[0] if vals else None

    def _cookie_token(self) -> str | None:
        raw_cookie = self.headers.get("Cookie")
        if not raw_cookie:
            return None
        jar = http.cookies.SimpleCookie()
        try:
            jar.load(raw_cookie)
        except Exception:
            return None
        morsel = jar.get("mc_token")
        return morsel.value if morsel else None

    def _is_authorized(self, parsed: urllib.parse.ParseResult) -> bool:
        expected = self.controller.session_token
        header_tok = self.headers.get("X-Session-Token")
        cookie_tok = self._cookie_token()
        query_tok = self._query_token(parsed)
        return any(
            tok is not None and secrets.compare_digest(tok, expected)
            for tok in (header_tok, cookie_tok, query_tok)
        )

    def _send_json(
        self, status: int, payload: Any, extra_headers: dict[str, str] | None = None
    ) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        if length > 2 * 1024 * 1024:
            raise ValueError("Request JSON payload too large.")
        raw = self.rfile.read(length)
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object.")
        return data

    def do_GET(self) -> None:
        parsed = self._parsed_url()
        path = parsed.path

        if path in ("/", "/index.html"):
            if not self._is_authorized(parsed):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
                return
            html_file = UI_DIR / "index.html"
            if not html_file.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "UI index.html missing"})
                return
            headers = {
                "Set-Cookie": (
                    f"mc_token={self.controller.session_token}; "
                    "HttpOnly; SameSite=Strict; Path=/"
                )
            }
            self._send_bytes(
                HTTPStatus.OK,
                "text/html; charset=utf-8",
                html_file.read_bytes(),
                extra_headers=headers,
            )
            return

        if path == "/styles.css":
            css_file = UI_DIR / "styles.css"
            if not css_file.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "styles.css missing"})
                return
            self._send_bytes(HTTPStatus.OK, "text/css; charset=utf-8", css_file.read_bytes())
            return

        if path == "/app.js":
            js_file = UI_DIR / "app.js"
            if not js_file.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "app.js missing"})
                return
            self._send_bytes(
                HTTPStatus.OK,
                "application/javascript; charset=utf-8",
                js_file.read_bytes(),
            )
            return

        if not path.startswith("/api/"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        if not self._is_authorized(parsed):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
            return

        if path == "/api/state":
            self._send_json(HTTPStatus.OK, self.controller.get_state_snapshot())
            return

        if path == "/api/preview/original":
            data = self.controller.get_preview_bytes("original")
            if data is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "No original preview"})
                return
            self._send_bytes(HTTPStatus.OK, "image/png", data)
            return

        if path == "/api/preview/colored":
            data = self.controller.get_preview_bytes("colored")
            if data is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "No colored preview"})
                return
            self._send_bytes(HTTPStatus.OK, "image/png", data)
            return

        if path == "/api/events":
            self._serve_sse()
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})

    def _serve_sse(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        sub_q = self.controller.subscribe()
        try:
            init_payload = json.dumps(self.controller.get_state_snapshot())
            self.wfile.write(f"event: state\ndata: {init_payload}\n\n".encode("utf-8"))
            self.wfile.flush()

            while not self.controller.shutdown_event.is_set():
                try:
                    ev_name, ev_data = sub_q.get(timeout=15.0)
                    msg = f"event: {ev_name}\ndata: {json.dumps(ev_data)}\n\n"
                    self.wfile.write(msg.encode("utf-8"))
                    self.wfile.flush()
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.controller.unsubscribe(sub_q)

    def do_POST(self) -> None:
        parsed = self._parsed_url()
        path = parsed.path

        if not path.startswith("/api/"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        if not self._is_authorized(parsed):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
            return

        try:
            if path == "/api/boot/retry":
                self.controller.start_boot()
                self._send_json(HTTPStatus.OK, {"retrying": True})
                return

            if path == "/api/pick-files":
                self._send_json(HTTPStatus.OK, self.controller.pick_files())
                return

            if path == "/api/pick-folder":
                self._send_json(HTTPStatus.OK, self.controller.pick_folder())
                return

            if path == "/api/pick-output-dir":
                self._send_json(HTTPStatus.OK, self.controller.pick_output_directory())
                return

            if path == "/api/upload":
                self._handle_upload()
                return

            if path == "/api/add-paths":
                body = self._read_json_body()
                raw_paths = body.get("paths", [])
                if not isinstance(raw_paths, list):
                    raise ValueError("'paths' must be a list of file paths.")
                mode = body.get("mode")
                result = self.controller.add_paths(
                    [Path(str(p)) for p in raw_paths], explicit_mode=mode
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/queue/select":
                body = self._read_json_body()
                res = self.controller.select_item(str(body.get("id", "")))
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/queue/move":
                body = self._read_json_body()
                res = self.controller.move_item(
                    str(body.get("id", "")), int(body.get("delta", 0))
                )
                self._send_json(HTTPStatus.OK, {"queue": res})
                return

            if path == "/api/queue/remove":
                body = self._read_json_body()
                res = self.controller.remove_item(str(body.get("id", "")))
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/queue/clear":
                self._send_json(HTTPStatus.OK, self.controller.clear_queue())
                return

            if path == "/api/output-dir":
                body = self._read_json_body()
                res = self.controller.set_output_directory(str(body.get("dir", "")))
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/output-format":
                body = self._read_json_body()
                res = self.controller.set_output_format(str(body.get("output_format", "auto")))
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/start":
                body = self._read_json_body()
                res = self.controller.start_job(body.get("settings"))
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/stop":
                self._send_json(HTTPStatus.OK, self.controller.stop_job())
                return

            if path == "/api/open-output":
                self.controller.open_last_output()
                self._send_json(HTTPStatus.OK, {"opened": True})
                return

            if path == "/api/show-folder":
                self.controller.show_last_output_folder()
                self._send_json(HTTPStatus.OK, {"opened": True})
                return

            if path == "/api/shutdown":
                if not self.controller.is_running:
                    self.controller.request_deferred_shutdown()
                self._send_json(
                    HTTPStatus.OK,
                    {"shutting_down": not self.controller.is_running},
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except PermissionError as exc:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except RuntimeError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def _handle_upload(self) -> None:
        if self.controller.is_running:
            raise RuntimeError("Cannot upload files while colorization is running.")
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            raise ValueError("Empty upload.")
        if length > MAX_UPLOAD_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": "File exceeds 512 MB upload limit."},
            )
            return

        raw_name = urllib.parse.unquote(self.headers.get("X-Filename", "upload.png"))
        safe_name = Path(raw_name).name or "upload.png"
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_UPLOAD_EXTS:
            raise ValueError(
                f"Unsupported file type '{ext}'. Use PDF, CBZ, CBR, CB7, CBT, EPUB, ZIP, PNG, JPG, WebP, AVIF, TIFF, GIF, or BMP."
            )

        dest = self.controller.upload_dir / safe_name
        if dest.exists():
            stem = dest.stem
            counter = 2
            while dest.exists():
                dest = self.controller.upload_dir / f"{stem}_{counter}{ext}"
                counter += 1

        remaining = length
        try:
            with open(dest, "wb") as out_f:
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    out_f.write(chunk)
                    remaining -= len(chunk)
        except Exception:
            dest.unlink(missing_ok=True)
            raise

        result = self.controller.add_paths([dest])
        self._send_json(HTTPStatus.OK, result)


def _find_app_browser() -> str | None:
    candidates = [
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Microsoft"
        / "Edge"
        / "Application"
        / "msedge.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        / "Microsoft"
        / "Edge"
        / "Application"
        / "msedge.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        / "Google"
        / "Chrome"
        / "Application"
        / "chrome.exe",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Google"
        / "Chrome"
        / "Application"
        / "chrome.exe",
        Path(os.environ.get("LocalAppData", ""))
        / "Google"
        / "Chrome"
        / "Application"
        / "chrome.exe",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def _launch_app_window(url: str) -> subprocess.Popen | None:
    browser_exe = _find_app_browser()
    if browser_exe:
        profile_dir = Path(tempfile.gettempdir()) / "manga_colorizer_app_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        return subprocess.Popen(
            [
                browser_exe,
                f"--app={url}",
                "--window-size=1220,820",
                f"--user-data-dir={profile_dir}",
                "--no-first-run",
                "--no-default-browser-check",
            ],
            cwd=str(ROOT_DIR),
        )
    webbrowser.open(url)
    return None


def _show_fatal_startup_error(err_text: str) -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.MessageBoxW(
                0,
                f"Manga Colorizer failed to start:\n\n{err_text}",
                "Manga Colorizer Error",
                0x10,
            )
            return
        except Exception:
            pass
    if sys.stderr is not None:
        print(err_text, file=sys.stderr)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Manga Colorizer local studio app.")
    parser.add_argument("--port", type=int, default=0, help="Port to bind on 127.0.0.1")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start server without launching browser window",
    )
    parser.add_argument(
        "--token",
        type=str,
        default="",
        help="Optional fixed session token (for automated testing)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    controller = AppController(session_token=args.token or None, auto_boot=True)
    server = MangaHTTPServer(("127.0.0.1", args.port), controller)
    actual_port = server.server_address[1]

    serve_thread = threading.Thread(target=server.serve_forever, daemon=True)
    serve_thread.start()

    url = f"http://127.0.0.1:{actual_port}/?token={controller.session_token}"

    try:
        if args.no_browser:
            print(f"SERVING {url}", flush=True)
            while not controller.shutdown_event.is_set():
                time.sleep(0.25)
        else:
            t_launch = time.monotonic()
            proc = _launch_app_window(url)
            if proc is not None:
                proc.wait()
                # If Edge handed off to an already-open profile window in <2s, stay alive
                # until /api/shutdown fires instead of killing the backend prematurely.
                if (time.monotonic() - t_launch) < 2.0 and not controller.shutdown_event.is_set():
                    while not controller.shutdown_event.is_set():
                        time.sleep(0.25)
            else:
                while not controller.shutdown_event.is_set():
                    time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        controller.cleanup()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        _show_fatal_startup_error(traceback.format_exc())
        raise
