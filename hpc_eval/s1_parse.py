"""Stage 1: parse every document with the CPU parsers.

  P0 `pymupdf_plain`: PyMuPDF page text only (no layout, no OCR); the cheapest possible baseline.
  P1 `ragevals`: the project's own pipeline (backend/app/ingest): text blocks, tables, captions, figure regions,
     RapidOCR for scanned pages and raster figures, figure-context documents.

Output per document: parsed/<parser>/<doc_id>.json.gz = {doc_id, parser, num_pages, ocr_pages, seconds, elements, error}
Docling (P2, GPU) runs separately in s1b_docling.py inside its own venv.

  python s1_parse.py [--workers 4]
"""
import argparse
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

from common import PARSED, RAW, exit_if_stopped, load_manifest, log, mark_done, should_stop, write_json


def parse_plain(path) -> dict:
    import pymupdf

    elements = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                elements.append({"page": i, "type": "page", "text": text})
        return {"num_pages": doc.page_count, "ocr_pages": 0, "elements": elements}


def parse_ragevals(path, doc_type: str) -> dict:
    from app.ingest.figures import add_figure_context

    if doc_type == "pdf":
        from app.ingest.pdf_parser import parse_pdf
        parsed = parse_pdf(path, None)
    elif doc_type == "image":
        from app.ingest.image_parser import parse_image
        parsed = parse_image(path, None)
    else:
        from app.ingest.pptx_parser import parse_pptx
        parsed = parse_pptx(path)
    add_figure_context(parsed.elements)
    return {"num_pages": parsed.num_pages, "ocr_pages": parsed.ocr_pages,
            "elements": [{"page": e.page, "type": e.element_type, "text": e.text, "meta": _small_meta(e.meta)}
                         for e in parsed.elements if e.text.strip()]}


def _small_meta(meta: dict) -> dict:
    return {k: meta[k] for k in ("label", "source", "ocr") if k in meta}


def work(parser: str, row: dict) -> dict:
    path = RAW / row["filename"]
    t0 = time.perf_counter()
    try:
        if parser == "pymupdf_plain":
            if row["type"] != "pdf":
                out = {"num_pages": 1, "ocr_pages": 0, "elements": []}  # images have no text layer
            else:
                out = parse_plain(path)
        else:
            out = parse_ragevals(path, row["type"])
        out["error"] = None
    except Exception:
        out = {"num_pages": 0, "ocr_pages": 0, "elements": [], "error": traceback.format_exc(limit=3)}
    out.update(doc_id=row["doc_id"], parser=parser, category=row["category"], seconds=time.perf_counter() - t0)
    write_json(PARSED / parser / f"{row['doc_id']}.json.gz", out, gz=True)
    return {"doc_id": row["doc_id"], "pages": out["num_pages"], "n": len(out["elements"]),
            "s": out["seconds"], "err": bool(out["error"])}


def main(workers: int) -> None:
    rows = load_manifest()
    for parser in ("pymupdf_plain", "ragevals"):
        todo = [r for r in rows if not (PARSED / parser / f"{r['doc_id']}.json.gz").exists()]
        log(f"{parser}: {len(rows)} docs, {len(todo)} to parse with {workers} workers")
        t0 = time.monotonic()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(work, parser, r) for r in todo]
            for i, fut in enumerate(as_completed(futures), start=1):
                r = fut.result()
                log(f"  [{parser} {i}/{len(todo)}] {r['doc_id']}: {r['pages']}p {r['n']} el {r['s']:.1f}s"
                    + (" ERROR" if r["err"] else ""))
                if should_stop():
                    for f in futures:
                        f.cancel()
                    break
        exit_if_stopped("s1_parse")
        log(f"{parser}: wall {time.monotonic() - t0:.0f}s")
    mark_done("s1_parse", {"workers": workers})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    main(ap.parse_args().workers)
