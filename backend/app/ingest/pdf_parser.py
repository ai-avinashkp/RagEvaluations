"""PDF → elements with PyMuPDF: text blocks, tables, captions, figure regions; OCR for scanned pages.

Figures are found without vision models: raster images and clusters of vector drawings. The text
inside each region (axis labels, legends, data labels) is read from the PDF's text layer, or by OCR for
raster figures, and later combined with the caption and in-text references (see figures.py).
"""

import re
from pathlib import Path

import pymupdf

from app.ingest.ocr import join_lines, ocr_pixmap
from app.ingest.types import ParsedDoc, ParsedElement

CAPTION_RE = re.compile(r"^\s*(Figure|Fig\.?|Chart|Graph|Exhibit|Table)\s*([A-Z]?\d+(?:[.\-]\d+)?)\s*[:.\-–—]?", re.I)
SCANNED_MAX_CHARS = 80
OCR_DPI = 200
PREVIEW_DPI = 72


def _overlap(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    """Fraction of a's area covered by b."""
    inter = pymupdf.Rect(a) & b
    return inter.get_area() / a.get_area() if a.get_area() and not inter.is_empty else 0.0


def _mostly_words(markdown: str) -> bool:
    content = re.sub(r"[|\-\s]|<br>|Col\d+", "", markdown)
    return bool(content) and sum(ch.isalnum() for ch in content) / len(content) > 0.6


def _caption_label(text: str) -> tuple[str, str] | None:
    m = CAPTION_RE.match(text)
    if not m:
        return None
    kind = "table" if m.group(1).lower() == "table" else "figure"
    return kind, f"{'Table' if kind == 'table' else 'Figure'} {m.group(2)}"


def _nearest_caption(rect: pymupdf.Rect, captions: list[dict], kind: str, max_gap: float = 72) -> dict | None:
    best, best_gap = None, max_gap
    for cap in captions:
        if cap["kind"] != kind or cap["used"]:
            continue
        c = cap["rect"]
        if min(rect.x1, c.x1) - max(rect.x0, c.x0) <= 0:  # no horizontal overlap
            continue
        gap = min(abs(c.y0 - rect.y1), abs(rect.y0 - c.y1))
        if gap < best_gap:
            best, best_gap = cap, gap
    if best:
        best["used"] = True
    return best


def _figure_regions(page: pymupdf.Page, table_rects: list[pymupdf.Rect]) -> list[tuple[pymupdf.Rect, str]]:
    pr = page.rect
    regions: list[tuple[pymupdf.Rect, str]] = []
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"]) & pr
        if r.is_empty or r.get_area() < 0.02 * pr.get_area() or r.get_area() > 0.9 * pr.get_area():
            continue  # icons/logos, or full-page backgrounds
        regions.append((r, "image"))
    try:
        clusters = page.cluster_drawings()
    except Exception:
        clusters = []
    for r in clusters:
        r = pymupdf.Rect(r) & pr
        if r.is_empty or r.width < 0.2 * pr.width or r.height < 0.08 * pr.height or r.get_area() > 0.9 * pr.get_area():
            continue  # rules, underlines, page frames
        regions.append((r, "vector"))
    regions = [(r, s) for r, s in regions if not any(_overlap(r, t) > 0.5 for t in table_rects)]
    # drop regions mostly contained in a larger one
    regions.sort(key=lambda x: -x[0].get_area())
    kept: list[tuple[pymupdf.Rect, str]] = []
    for r, s in regions:
        if not any(_overlap(r, k) > 0.7 for k, _ in kept):
            kept.append((r, s))
    return kept


def _parse_scanned_page(page: pymupdf.Page, page_no: int) -> list[ParsedElement]:
    scale = 72 / OCR_DPI
    lines = ocr_pixmap(page.get_pixmap(dpi=OCR_DPI))
    if not lines:
        return []
    bbox = [min(b[0] for b, _ in lines) * scale, min(b[1] for b, _ in lines) * scale,
            max(b[2] for b, _ in lines) * scale, max(b[3] for b, _ in lines) * scale]
    return [ParsedElement(page_no, "text", join_lines(lines), bbox, {"source": "ocr"})]


def _parse_page(page: pymupdf.Page, page_no: int) -> tuple[list[ParsedElement], bool]:
    pr = page.rect
    blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
    chars = sum(len(b[4].strip()) for b in blocks)
    big_image = any((pymupdf.Rect(i["bbox"]) & pr).get_area() > 0.5 * pr.get_area() for i in page.get_image_info())
    if chars < SCANNED_MAX_CHARS and big_image:
        return _parse_scanned_page(page, page_no), True

    elements: list[ParsedElement] = []
    captions = []
    for b in blocks:
        label = _caption_label(b[4])
        if label:
            captions.append({"kind": label[0], "label": label[1], "text": " ".join(b[4].split()),
                             "rect": pymupdf.Rect(b[:4]), "used": False})

    table_rects: list[pymupdf.Rect] = []
    try:
        tables = page.find_tables().tables
    except Exception:
        tables = []
    for t in tables:
        md = (t.to_markdown() or "").strip()
        if not md or t.row_count < 2 or t.col_count < 2 or not _mostly_words(md):
            continue  # equation matrices and layout boxes are often detected as tables
        rect = pymupdf.Rect(t.bbox)
        table_rects.append(rect)
        cap = _nearest_caption(rect, captions, "table")
        text = f"[{cap['label']}] {cap['text']}\n{md}" if cap else md
        elements.append(ParsedElement(page_no, "table", text, list(rect),
                                      {"label": cap["label"] if cap else None, "caption": cap["text"] if cap else None}))

    figure_rects: list[pymupdf.Rect] = []
    for rect, source in _figure_regions(page, table_rects):
        inner = page.get_text("text", clip=rect).strip()
        ocr_used = False
        if source == "image" and len(inner) < 20:
            inner = join_lines(ocr_pixmap(page.get_pixmap(dpi=150, clip=rect)))
            ocr_used = True
        cap = _nearest_caption(rect, captions, "figure")
        if not cap and len(inner) < 10:
            continue  # decorative image with no caption and no text
        figure_rects.append(rect)
        elements.append(ParsedElement(page_no, "figure", inner, list(rect), {
            "label": cap["label"] if cap else None,
            "caption": cap["text"] if cap else None,
            "inner_text": inner,
            "source": source,
            "ocr": ocr_used,
        }))

    # figure captions with no detected region (e.g. two charts merged into one drawing cluster)
    for cap in captions:
        if cap["kind"] == "figure" and not cap["used"]:
            elements.append(ParsedElement(page_no, "figure", "", list(cap["rect"]), {
                "label": cap["label"], "caption": cap["text"], "inner_text": "", "source": "caption_only", "ocr": False,
            }))

    caption_rects = [c["rect"] for c in captions]
    for b in blocks:
        rect = pymupdf.Rect(b[:4])
        if any(_overlap(rect, t) > 0.5 for t in table_rects + figure_rects):
            continue  # already captured as table or figure inner text
        text = " ".join(b[4].split())
        etype = "caption" if any(rect == c for c in caption_rects) else "text"
        elements.append(ParsedElement(page_no, etype, text, list(rect)))
    return elements, False


def parse_pdf(path: Path, preview_dir: Path | None = None) -> ParsedDoc:
    elements: list[ParsedElement] = []
    ocr_pages = 0
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            page_elements, ocr = _parse_page(page, i)
            elements.extend(page_elements)
            ocr_pages += ocr
            if preview_dir:
                preview_dir.mkdir(parents=True, exist_ok=True)
                page.get_pixmap(dpi=PREVIEW_DPI).save(preview_dir / f"{i}.png")
        num_pages = doc.page_count
    return ParsedDoc(num_pages, elements, ocr_pages)
