from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    doc_key: Mapped[str] = mapped_column(String(128), unique=True)  # manifest doc_id, e.g. arxiv_2411.01234
    filename: Mapped[str] = mapped_column(String(512), unique=True)  # relative to data/raw
    doc_type: Mapped[str] = mapped_column(String(32))  # pdf | pptx | image
    category: Mapped[str] = mapped_column(String(32))  # arxiv | financebench | worldbank | wb_slides | wb_scanned | owid | own
    domain: Mapped[str | None] = mapped_column(String(64))
    source_url: Mapped[str | None] = mapped_column(Text)
    license: Mapped[str | None] = mapped_column(String(64))
    num_pages: Mapped[int] = mapped_column(Integer, default=0)
    has_charts: Mapped[bool] = mapped_column(Boolean, default=False)
    has_tables: Mapped[bool] = mapped_column(Boolean, default=False)
    is_scanned: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(32), default="uploaded")  # uploaded | parsed | indexed | error
    meta: Mapped[dict] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Element(Base):
    """A parsed unit of a document page: text block, table, caption, or figure-context doc."""

    __tablename__ = "elements"

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    page: Mapped[int] = mapped_column(Integer)  # 1-based
    element_type: Mapped[str] = mapped_column(String(32))  # text | table | caption | figure
    bbox: Mapped[list | None] = mapped_column(JSONB)
    text: Mapped[str] = mapped_column(Text)
    meta: Mapped[dict] = mapped_column(JSONB, default=dict)  # label, caption, source (vector|image|ocr|pptx_chart), ...
    parent_id: Mapped[int | None] = mapped_column(ForeignKey("elements.id"))


class QASet(Base):
    __tablename__ = "qa_sets"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(128), unique=True)
    frozen: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class QAItem(Base):
    __tablename__ = "qa_items"

    id: Mapped[int] = mapped_column(primary_key=True)
    qa_set_id: Mapped[int] = mapped_column(ForeignKey("qa_sets.id", ondelete="CASCADE"), index=True)
    question: Mapped[str] = mapped_column(Text)
    gold_answer: Mapped[str] = mapped_column(Text)
    answer_type: Mapped[str] = mapped_column(String(16), default="text")  # text | number | list | bool
    gold_doc_ids: Mapped[list] = mapped_column(JSONB, default=list)
    gold_pages: Mapped[list] = mapped_column(JSONB, default=list)  # [[doc_id, page], ...]
    evidence_modality: Mapped[str] = mapped_column(String(32))  # text | table | chart | image | multi_page | cross_doc | unanswerable
    difficulty: Mapped[str | None] = mapped_column(String(16))
    verified: Mapped[bool] = mapped_column(Boolean, default=False)


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    qa_set_id: Mapped[int] = mapped_column(ForeignKey("qa_sets.id"))
    rag_types: Mapped[list] = mapped_column(JSONB)
    config: Mapped[dict] = mapped_column(JSONB, default=dict)
    status: Mapped[str] = mapped_column(String(32), default="queued")  # queued | running | done | error
    summary: Mapped[dict | None] = mapped_column(JSONB)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class EvalResult(Base):
    __tablename__ = "eval_results"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("eval_runs.id", ondelete="CASCADE"), index=True)
    qa_item_id: Mapped[int] = mapped_column(ForeignKey("qa_items.id"), index=True)
    rag_type: Mapped[str] = mapped_column(String(32), index=True)
    answer: Mapped[str] = mapped_column(Text)
    retrieved: Mapped[list] = mapped_column(JSONB)  # [{element_id, doc_id, page, score}, ...]
    metrics: Mapped[dict] = mapped_column(JSONB)
    latency_ms: Mapped[float] = mapped_column(Float)
