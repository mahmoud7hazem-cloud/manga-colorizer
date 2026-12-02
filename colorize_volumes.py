from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import fitz
import torch

from colorize_pipeline import ROOT_DIR, ColorizeConfig, ColorizerEngine


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for batch volume colorization."""
    parser = argparse.ArgumentParser(
        description="Resumably colorize Tokyo Ghoul manga PDF volumes on CUDA."
    )
    parser.add_argument("--start", type=int, default=2, help="First volume number (default: 2)")
    parser.add_argument("--end", type=int, default=14, help="Last volume number (default: 14)")
    parser.add_argument("--size", type=int, default=768, help="Model render width (default: 768)")
    parser.add_argument("--dpi", type=int, default=150, help="PDF render DPI (default: 150)")
    parser.add_argument(
        "--denoise-sigma",
        type=int,
        default=25,
        help="Denoiser strength 0-100 (default: 25)",
    )
    return parser.parse_args()


def _is_complete_pdf(pdf_path: Path, expected_pages: int) -> bool:
    """Return True if pdf_path exists, opens cleanly, and matches expected_pages."""
    if not pdf_path.is_file():
        return False
    try:
        with fitz.open(str(pdf_path)) as doc:
            return len(doc) == expected_pages
    except Exception:
        return False


def main() -> None:
    """Run resumable batch colorization across the requested volume range."""
    args = parse_args()
    if args.start > args.end:
        raise ValueError(f"--start ({args.start}) must be <= --end ({args.end}).")

    engine = ColorizerEngine()
    batch_start = time.monotonic()
    processed: list[tuple[int, int, float, float]] = []
    skipped: list[tuple[int, int]] = []

    for vol in range(args.start, args.end + 1):
        in_pdf = ROOT_DIR / f"Tokyo Ghoul Volume {vol} - PDF Room.pdf"
        out_pdf = ROOT_DIR / f"tokyo_ghoul_vol{vol}_colored.pdf"

        if not in_pdf.is_file():
            raise FileNotFoundError(f"Input PDF not found: {in_pdf}")

        with fitz.open(str(in_pdf)) as in_doc:
            expected_pages = len(in_doc)

        if _is_complete_pdf(out_pdf, expected_pages):
            print(
                f"[Vol {vol}] SKIP (already complete: {expected_pages} pages)",
                flush=True,
            )
            skipped.append((vol, expected_pages))
            continue

        print(
            f"[Vol {vol}] START ({expected_pages} pages) -> {out_pdf.name}",
            flush=True,
        )
        vol_start = time.monotonic()

        def on_event(event: dict, _vol: int = vol) -> None:
            etype = event.get("type")
            if etype == "status":
                msg = event.get("message", "")
                if msg.startswith("Loading") or msg == "Saving PDF...":
                    print(f"[Vol {_vol}] {msg}", flush=True)
            elif etype == "progress":
                cur = event["current"]
                tot = event["total"]
                elapsed = event["elapsed"]
                if cur % 25 == 0 or cur == tot:
                    rate = elapsed / cur if cur > 0 else 0.0
                    eta = rate * (tot - cur)
                    print(
                        f"[Vol {_vol}] {cur}/{tot} pages ({elapsed:.1f}s, ~{eta:.0f}s left)",
                        flush=True,
                    )
            elif etype == "done":
                size_mb = out_pdf.stat().st_size / (1024 * 1024)
                vol_elapsed = time.monotonic() - vol_start
                print(
                    f"[Vol {_vol}] DONE in {vol_elapsed:.1f}s ({size_mb:.2f} MB)",
                    flush=True,
                )

        config = ColorizeConfig(
            input_path=in_pdf,
            input_mode="pdf",
            output_path=out_pdf,
            device="cuda",
            size=args.size,
            denoise=True,
            denoise_sigma=args.denoise_sigma,
            dpi=args.dpi,
            page_range="",
        )
        result = engine.run_job(config, threading.Event(), on_event)
        if result is None:
            raise RuntimeError(f"Colorization job cancelled unexpectedly on Vol {vol}.")

        vol_elapsed = time.monotonic() - vol_start
        size_mb = out_pdf.stat().st_size / (1024 * 1024)
        processed.append((vol, expected_pages, vol_elapsed, size_mb))

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_elapsed = time.monotonic() - batch_start
    print("\n=== Batch Summary ===", flush=True)
    print(
        f"Skipped: {len(skipped)} volume(s) | Processed: {len(processed)} volume(s) | "
        f"Total time: {total_elapsed:.1f}s ({total_elapsed / 60:.1f} min)",
        flush=True,
    )
    for vol, pages in skipped:
        print(f"  Vol {vol:2d}: skipped ({pages} pages)", flush=True)
    for vol, pages, elapsed, size_mb in processed:
        print(
            f"  Vol {vol:2d}: {pages} pages, {elapsed:.1f}s ({elapsed / pages:.2f}s/p), {size_mb:.2f} MB",
            flush=True,
        )


if __name__ == "__main__":
    main()
