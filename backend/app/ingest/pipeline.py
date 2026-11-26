"""Parse a file (CPU, process-pool safe) and store the result in Postgres."""

import csv
import json
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.ingest.figures import add_figure_context
from app.ingest.image_parser import parse_image
from app.ingest.pdf_parser import parse_pdf
from app.ingest.pptx_parser import parse_pptx
from app.ingest.types import ParsedDoc
from app.models import Document, Element


def parse_file(filename: str, doc_type: str, doc_key: str) -> ParsedDoc:
    path = settings.raw_dir / filename
    preview_dir = settings.pages_dir / doc_key
    if doc_type == "pdf":
        parsed = parse_pdf(path, preview_dir)
    elif doc_type == "pptx":
        parsed = parse_pptx(path)
    elif doc_type == "image":
        parsed = parse_image(path, preview_dir)
    else:
        raise ValueError(f"unsupported doc type: {doc_type}")
    add_figure_context(parsed.elements)
    return parsed


async def store_parsed(session: AsyncSession, row: dict, parsed: ParsedDoc | None, error: str | None = None) -> Document:
    doc = (await session.execute(select(Document).where(Document.doc_key == row["doc_id"]))).scalar_one_or_none()
    if doc is None:
        doc = Document(doc_key=row["doc_id"], filename=row["filename"])
        session.add(doc)
    else:
        await session.execute(delete(Element).where(Element.document_id == doc.id))
    doc.doc_type = row["type"]
    doc.category = row["category"]
    doc.domain = row.get("domain") or None
    doc.source_url = row.get("source_url") or None
    doc.license = row.get("license") or None
    meta = json.loads(row.get("meta") or "{}")
    if error:
        doc.status, doc.meta = "error", {**meta, "error": error}
        await session.commit()
        return doc
    doc.num_pages = parsed.num_pages
    doc.has_tables, doc.has_charts, doc.is_scanned = parsed.has_tables, parsed.has_charts, parsed.is_scanned
    doc.meta = {**meta, "ocr_pages": parsed.ocr_pages}
    doc.status = "parsed"
    await session.flush()
    session.add_all(
        Element(document_id=doc.id, page=e.page, element_type=e.element_type, bbox=e.bbox, text=e.text, meta=e.meta)
        for e in parsed.elements
    )
    await session.commit()
    return doc


def read_manifest() -> list[dict]:
    if not settings.manifest_path.exists():
        return []
    with open(settings.manifest_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_manifest(row: dict) -> None:
    rows = {r["doc_id"]: r for r in read_manifest()}
    rows[row["doc_id"]] = row
    fields = ["doc_id", "filename", "type", "category", "domain", "source_url", "license", "meta"]
    with open(settings.manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(rows.values(), key=lambda r: r["doc_id"]))


def doc_type_for(path: Path) -> str | None:
    return {".pdf": "pdf", ".pptx": "pptx", ".png": "image", ".jpg": "image", ".jpeg": "image"}.get(path.suffix.lower())
