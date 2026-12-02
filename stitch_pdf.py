import argparse
from pathlib import Path
import sys
import fitz


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stitch PNG pages into a single PDF in strict filename order."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("pages_bw/colorization"),
        help="Directory containing colored PNG pages (default: pages_bw/colorization)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tokyo_ghoul_vol1_colored.pdf"),
        help="Output PDF file path (default: tokyo_ghoul_vol1_colored.pdf)",
    )
    return parser.parse_args()


def stitch_pngs(input_dir: Path, output_path: Path) -> tuple[int, int]:
    if not input_dir.exists() or not input_dir.is_dir():
        print(f"Error: input directory not found: {input_dir}", file=sys.stderr)
        sys.exit(1)

    png_files = sorted(
        (p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"),
        key=lambda p: p.name,
    )
    if not png_files:
        print(f"Error: no PNG files found in {input_dir}", file=sys.stderr)
        sys.exit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with fitz.open() as out:
        for img_path in png_files:
            pix = fitz.Pixmap(str(img_path))
            width, height = pix.width, pix.height
            pix = None
            page = out.new_page(width=width, height=height)
            page.insert_image(page.rect, filename=str(img_path))
        out.save(str(output_path), deflate=True, garbage=3)

    size_bytes = output_path.stat().st_size
    return len(png_files), size_bytes


def main() -> None:
    args = parse_args()
    page_count, size_bytes = stitch_pngs(args.input_dir, args.output)
    size_mb = size_bytes / (1024 * 1024)
    print(
        f"Stitched {page_count} pages into {args.output} "
        f"({size_mb:.2f} MB, {size_bytes:,} bytes)"
    )


if __name__ == "__main__":
    main()
