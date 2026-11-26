import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from qdrant_client import AsyncQdrantClient
from sqlalchemy import text

from app import cache
from app.api import documents
from app.config import RAG_TYPE, RagType, settings
from app.db import create_tables, engine

log = logging.getLogger("ragevals")
qdrant = AsyncQdrantClient(url=settings.qdrant_url)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        await create_tables()
    except Exception as exc:  # keep the API up so /health can report what is missing
        log.error("Postgres not ready, tables not created: %s", exc)
    yield
    await cache.client.aclose()
    await qdrant.close()
    await engine.dispose()


app = FastAPI(title="RagEvals", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(documents.router)


@app.get("/health")
async def health() -> dict:
    status: dict[str, str] = {}
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        status["postgres"] = "ok"
    except Exception as exc:
        status["postgres"] = f"error: {exc.__class__.__name__}"
    try:
        await cache.client.ping()
        status["redis"] = "ok"
    except Exception as exc:
        status["redis"] = f"error: {exc.__class__.__name__}"
    try:
        await qdrant.get_collections()
        status["qdrant"] = "ok"
    except Exception as exc:
        status["qdrant"] = f"error: {exc.__class__.__name__}"
    status["gemini_key"] = "set" if settings.google_api_key else "missing"
    return status


@app.get("/config")
async def config() -> dict:
    return {
        "rag_type": RAG_TYPE,
        "rag_types": [t.value for t in RagType],
        "embed_model": settings.embed_model,
        "rerank_model": settings.rerank_model,
        "generator": {"provider": settings.generator_provider, "model": settings.generator_model},
        "judge_model": settings.gemini_model,
    }
