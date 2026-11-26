import json
import re
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db import SessionLocal, get_session
from app.ingest.pipeline import append_manifest, doc_type_for, parse_file, store_parsed
from app.models import Document, Element

router = APIRouter(prefix="/documents", tags=["documents"])


def _doc_dict(d: Document) -> dict:
    return {
        "id": d.id, "doc_key": d.doc_key, "filename": d.filename, "doc_type": d.doc_type, "category": d.category,
        "domain": d.domain, "source_url": d.source_url, "license": d.license, "num_pages": d.num_pages,
        "has_charts": d.has_charts, "has_tables": d.has_tables, "is_scanned": d.is_scanned,
        "status": d.status, "meta": d.meta, "created_at": d.created_at,
    }


@router.get("")
async def list_documents(
    category: str | None = None, doc_type: str | None = None, status: str | None = None,
    session: AsyncSession = Depends(get_session),
) -> list[dict]:
    q = select(Document).order_by(Document.doc_key)
    if category:
        q = q.where(Document.category == category)
    if doc_type:
        q = q.where(Document.doc_type == doc_type)
    if status:
        q = q.where(Document.status == status)
    return [_doc_dict(d) for d in (await session.execute(q)).scalars()]


@router.get("/stats")
async def corpus_stats(session: AsyncSession = Depends(get_session)) -> dict:
    by_category = (await session.execute(
        select(Document.category, func.count(), func.sum(Document.num_pages)).group_by(Document.category)
    )).all()
    by_element = (await session.execute(select(Element.element_type, func.count()).group_by(Element.element_type))).all()
    return {
        "categories": {c: {"documents": n, "pages": int(p or 0)} for c, n, p in by_category},
        "elements": dict(by_element),
    }


@router.get("/{doc_id}")
async def get_document(doc_id: int, session: AsyncSession = Depends(get_session)) -> dict:
    doc = await session.get(Document, doc_id)
    if not doc:
        raise HTTPException(404, "document not found")
    counts = (await session.execute(
        select(Element.element_type, func.count()).where(Element.document_id == doc_id).group_by(Element.element_type)
    )).all()
    return {**_doc_dict(doc), "element_counts": dict(counts)}


@router.get("/{doc_id}/elements")
async def get_elements(
    doc_id: int, page: int | None = None, element_type: str | None = None,
    session: AsyncSession = Depends(get_session),
) -> list[dict]:
    q = select(Element).where(Element.document_id == doc_id).order_by(Element.page, Element.id)
    if page is not None:
        q = q.where(Element.page == page)
    if element_type:
        q = q.where(Element.element_type == element_type)
    return [
        {"id": e.id, "page": e.page, "element_type": e.element_type, "bbox": e.bbox, "text": e.text, "meta": e.meta}
        for e in (await session.execute(q)).scalars()
    ]


@router.get("/{doc_id}/pages/{page}")
async def get_page_image(doc_id: int, page: int, session: AsyncSession = Depends(get_session)) -> FileResponse:
    doc = await session.get(Document, doc_id)
    path = settings.pages_dir / doc.doc_key / f"{page}.png" if doc else None
    if not path or not path.exists():
        raise HTTPException(404, "page preview not found")
    return FileResponse(path, media_type="image/png")


async def _ingest_upload(row: dict) -> None:
    try:
        parsed, error = await run_in_threadpool(parse_file, row["filename"], row["type"], row["doc_id"]), None
    except Exception as exc:
        parsed, error = None, f"{type(exc).__name__}: {exc}"
    async with SessionLocal() as session:
        await store_parsed(session, row, parsed, error)


@router.post("", status_code=202)
async def upload_documents(files: list[UploadFile], background: BackgroundTasks) -> list[dict]:
    own_dir = settings.raw_dir / "own"
    own_dir.mkdir(parents=True, exist_ok=True)
    accepted = []
    for upload in files:
        name = re.sub(r"[^\w.\-]", "_", Path(upload.filename or "upload").name)
        doc_type = doc_type_for(Path(name))
        if not doc_type:
            raise HTTPException(415, f"unsupported file type: {name}")
        (own_dir / name).write_bytes(await upload.read())
        row = {"doc_id": f"own_{Path(name).stem}", "filename": f"own/{name}", "type": doc_type, "category": "own",
               "domain": "", "source_url": "", "license": "private", "meta": json.dumps({})}
        append_manifest(row)
        background.add_task(_ingest_upload, row)
        accepted.append({"doc_key": row["doc_id"], "filename": row["filename"], "status": "parsing"})
    return accepted
