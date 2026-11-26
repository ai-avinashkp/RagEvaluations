"""CPU OCR (RapidOCR / ONNX) for scanned pages, raster figures, slide pictures and dashboard images."""

from functools import lru_cache

import numpy as np
import pymupdf

# Parsing runs in a process pool; cap ONNX threads per worker so workers don't oversubscribe the CPU.
OCR_THREADS = 2


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR(intra_op_num_threads=OCR_THREADS, inter_op_num_threads=1)


def ocr_image(image: bytes | np.ndarray, min_score: float = 0.5) -> list[tuple[list[float], str]]:
    """Return [(bbox [x0,y0,x1,y1] in image pixels, text)] in reading order."""
    result, _ = _engine()(image)
    lines = []
    for box, text, score in result or []:
        if float(score) < min_score or not text.strip():
            continue
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        lines.append(([min(xs), min(ys), max(xs), max(ys)], text.strip()))
    lines.sort(key=lambda line: (round(line[0][1] / 10), line[0][0]))
    return lines


def ocr_pixmap(pix: pymupdf.Pixmap) -> list[tuple[list[float], str]]:
    return ocr_image(pix.tobytes("png"))


def join_lines(lines: list[tuple[list[float], str]]) -> str:
    """Group OCR lines that share a row so table-like layouts stay readable."""
    rows: list[list[str]] = []
    last_y = None
    for bbox, text in lines:
        y = round(bbox[1] / 10)
        if last_y is None or y != last_y:
            rows.append([])
        rows[-1].append(text)
        last_y = y
    return "\n".join(" ".join(r) for r in rows)
