"""Chart / dashboard image → one figure element built from OCR text."""

from pathlib import Path

import pymupdf

from app.ingest.ocr import join_lines, ocr_image
from app.ingest.types import ParsedDoc, ParsedElement


def parse_image(path: Path, preview_dir: Path | None = None) -> ParsedDoc:
    lines = ocr_image(path.read_bytes())
    inner = join_lines(lines)
    with pymupdf.open(path) as doc:  # PyMuPDF opens images as 1-page documents
        page = doc[0]
        bbox = list(page.rect)
        if preview_dir:
            preview_dir.mkdir(parents=True, exist_ok=True)
            page.get_pixmap(dpi=72).save(preview_dir / "1.png")
    # the first OCR line of a chart export is usually its title
    title = lines[0][1] if lines else path.stem.replace("-", " ")
    element = ParsedElement(1, "figure", inner, bbox,
                            {"label": None, "caption": title, "inner_text": inner, "source": "image", "ocr": True})
    return ParsedDoc(1, [element] if inner else [], 1)
