"""Stage 1b: parse the FinanceBench filings with Docling on the GPU (P2 `docling`), within a time budget.

Docling (layout model + TableFormer) is the layout-aware parser named in REQUIREMENTS.md. OCR is off: all
FinanceBench filings are digital PDFs. Documents are processed in order of how many questions they carry, so a
budget cut still covers the most questions; the parser comparison later uses only the documents all parsers cover.

  python s1b_docling.py [--budget-min 150]
"""
import argparse
import time
import traceback
from collections import Counter

from common import PARSED, RAW, load_fb_questions, load_manifest, log, mark_done, should_stop, write_json

PARSER = "docling"


def build_converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption
    try:
        from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    except ImportError:
        from docling.datamodel.pipeline_options import AcceleratorDevice, AcceleratorOptions

    opts = PdfPipelineOptions()
    opts.do_ocr = False
    opts.do_table_structure = True
    opts.table_structure_options.mode = TableFormerMode.FAST
    opts.generate_page_images = False
    opts.accelerator_options = AcceleratorOptions(num_threads=8, device=AcceleratorDevice.CUDA)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def to_elements(doc) -> list[dict]:
    from docling_core.types.doc import PictureItem, TableItem, TextItem

    elements = []
    for item, _level in doc.iterate_items():
        if not getattr(item, "prov", None):
            continue
        page = item.prov[0].page_no
        if isinstance(item, TableItem):
            caption = item.caption_text(doc) or ""
            text = (caption + "\n" if caption else "") + item.export_to_markdown(doc=doc)
            etype = "table"
        elif isinstance(item, PictureItem):
            text = item.caption_text(doc) or ""
            etype = "figure"
        elif isinstance(item, TextItem):
            text = item.text
            label = str(getattr(item, "label", ""))
            etype = "caption" if "caption" in label else "text"
        else:
            continue
        if text.strip():
            elements.append({"page": page, "type": etype, "text": text.strip()})
    return elements


def main(budget_min: float) -> None:
    import torch

    counts = Counter(d for q in load_fb_questions() for d in q["gold_docs"])
    rows = [r for r in load_manifest() if r["category"] == "financebench"]
    rows.sort(key=lambda r: -counts.get(r["doc_id"], 0))
    todo = [r for r in rows if not (PARSED / PARSER / f"{r['doc_id']}.json.gz").exists()]
    log(f"docling: {len(rows)} FinanceBench docs, {len(todo)} to parse, budget {budget_min:.0f} min")
    converter = build_converter()
    t_start = time.monotonic()
    for i, row in enumerate(todo, start=1):
        if should_stop() or (time.monotonic() - t_start) / 60 > budget_min:
            log("docling: budget reached or stop requested")
            break
        t0 = time.perf_counter()
        try:
            res = converter.convert(str(RAW / row["filename"]))
            out = {"num_pages": len(res.document.pages), "ocr_pages": 0, "elements": to_elements(res.document),
                   "error": None}
        except Exception:
            out = {"num_pages": 0, "ocr_pages": 0, "elements": [], "error": traceback.format_exc(limit=3)}
        out.update(doc_id=row["doc_id"], parser=PARSER, category=row["category"], seconds=time.perf_counter() - t0,
                   peak_vram_gb=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None)
        write_json(PARSED / PARSER / f"{row['doc_id']}.json.gz", out, gz=True)
        log(f"  [docling {i}/{len(todo)}] {row['doc_id']}: {out['num_pages']}p {len(out['elements'])} el "
            f"{out['seconds']:.1f}s" + (" ERROR" if out["error"] else ""))
    covered = len(list((PARSED / PARSER).glob("*.json.gz")))
    if not should_stop():
        mark_done("s1b_docling", {"covered_docs": covered, "total_docs": len(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-min", type=float, default=150)
    main(ap.parse_args().budget_min)
