from pathlib import Path
import fitz

PDF_PATH = Path("Tokyo Ghoul Volume 1 - PDF Room.pdf")
OUT_DIR = Path("pages_bw")
DPI = 150


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with fitz.open(PDF_PATH) as doc:
        for i, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=DPI)
            pix.save(OUT_DIR / f"page_{i:04d}.png")
        print(f"Extracted {len(doc)} pages to {OUT_DIR}/")


if __name__ == "__main__":
    main()
