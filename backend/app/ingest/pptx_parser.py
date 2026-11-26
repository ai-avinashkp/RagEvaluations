"""PPTX → elements with python-pptx: slide text, speaker notes, tables, native chart data, OCR of pictures."""

from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from app.ingest.ocr import join_lines, ocr_image
from app.ingest.types import ParsedDoc, ParsedElement

EMU_PER_PT = 12700
MIN_PICTURE_BYTES = 20_000


def _bbox(shape) -> list[float] | None:
    if shape.left is None or shape.top is None:
        return None
    x0, y0 = shape.left / EMU_PER_PT, shape.top / EMU_PER_PT
    return [x0, y0, x0 + (shape.width or 0) / EMU_PER_PT, y0 + (shape.height or 0) / EMU_PER_PT]


def _iter_shapes(shapes):
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_shapes(shape.shapes)
        else:
            yield shape


def _table_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _chart_text(chart) -> tuple[str, str | None]:
    title = chart.chart_title.text_frame.text.strip() if chart.has_title else None
    parts = [f"Chart type: {getattr(chart.chart_type, 'name', chart.chart_type)}"]
    for plot in chart.plots:
        categories = [str(c) for c in plot.categories]
        series = [(s.name or f"series {i + 1}", list(s.values)) for i, s in enumerate(plot.series)]
        rows = [["category"] + [name for name, _ in series]]
        for i, cat in enumerate(categories):
            values = [vals[i] if i < len(vals) else None for _, vals in series]
            rows.append([cat] + ["" if v is None else f"{v:g}" for v in values])
        parts.append(_table_markdown(rows))
    return "\n".join(parts), title


def parse_pptx(path: Path) -> ParsedDoc:
    prs = Presentation(str(path))
    elements: list[ParsedElement] = []
    ocr_slides = 0
    for page_no, slide in enumerate(prs.slides, start=1):
        texts: list[str] = []
        for shape in _iter_shapes(slide.shapes):
            if shape.has_text_frame and shape.text_frame.text.strip():
                texts.append(shape.text_frame.text.strip())
            if getattr(shape, "has_table", False) and shape.has_table:
                rows = [[cell.text.strip() for cell in row.cells] for row in shape.table.rows]
                elements.append(ParsedElement(page_no, "table", _table_markdown(rows), _bbox(shape)))
            if getattr(shape, "has_chart", False) and shape.has_chart:
                data, title = _chart_text(shape.chart)
                elements.append(ParsedElement(page_no, "figure", data, _bbox(shape),
                                              {"label": None, "caption": title, "inner_text": data, "source": "pptx_chart"}))
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                blob = shape.image.blob
                if len(blob) >= MIN_PICTURE_BYTES:
                    inner = join_lines(ocr_image(blob))
                    if len(inner) >= 10:
                        ocr_slides += 1
                        elements.append(ParsedElement(page_no, "figure", inner, _bbox(shape),
                                                      {"label": None, "caption": None, "inner_text": inner, "source": "image", "ocr": True}))
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                texts.append(f"Speaker notes: {notes}")
        if texts:
            elements.append(ParsedElement(page_no, "text", "\n".join(texts), None))
    return ParsedDoc(len(prs.slides), elements, 0)
