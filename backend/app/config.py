from enum import Enum
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]


class RagType(str, Enum):
    NAIVE = "naive"                  # fixed chunks, dense top-k
    HYBRID = "hybrid"                # dense + sparse/BM25, RRF fusion
    HYBRID_RERANK = "hybrid_rerank"  # hybrid + cross-encoder rerank
    PARENT_CHILD = "parent_child"    # retrieve small chunks, return parent section
    QUERY_REWRITE = "query_rewrite"  # multi-query / HyDE, then hybrid_rerank
    ELEMENT_AWARE = "element_aware"  # separate text / table / figure-context indexes
    GRAPH_RAG = "graph_rag"          # optional
    AGENTIC = "agentic"              # optional


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT_DIR / ".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/ragevals"
    redis_url: str = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6333"

    rag_type: RagType = RagType.HYBRID_RERANK
    embed_model: str = "BAAI/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    generator_provider: str = "local"  # local | gemini
    generator_model: str = "Qwen/Qwen3-4B-Instruct-2507"
    generator_4bit: bool = True

    google_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_rpm: int = 10

    cache_ttl_seconds: int = 60 * 60 * 24 * 30
    data_dir: Path = ROOT_DIR / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def pages_dir(self) -> Path:
        return self.data_dir / "pages"

    @property
    def manifest_path(self) -> Path:
        return self.data_dir / "manifest.csv"


settings = Settings()

# Global default RAG approach; queries and eval runs may override it per request.
RAG_TYPE: RagType = settings.rag_type
