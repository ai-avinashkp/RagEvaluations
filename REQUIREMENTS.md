# RagEvals — Requirements

Goal: evaluate different RAG approaches on **100+ PDFs (plus PPTX and dashboards)**, including questions
whose answers live in **charts, graphs, tables and images**. Charts and images are handled **without
vision models**, through text-side signals (see §2.1).

Decisions (2026-11-25): no vision models · Postgres = local install (not Docker) · generator local, judge = Gemini (free API key in `.env`).

---

## 0. Environment

| Item | Value | Implication |
|---|---|---|
| Conda env | `envPyTorch`: Python 3.10, torch 2.11+cu128, transformers 5.x, bitsandbytes | Backend, embeddings, reranker and local LLM run here natively on the GPU |
| GPU | RTX 3070 Ti Laptop, 8 GB | 4-bit 3–4B LLM (~3 GB) + bge-m3 (~2.3 GB) + reranker (~1.1 GB) fit together |
| Postgres | 18, local Windows service | Metadata, parsed elements, QA sets, eval runs/results |
| Docker | Compose v5 | **Redis** + **Qdrant** only (frontend later) |
| Node | 25 | React (Vite) frontend |

---

## 1. Data / document requirements

### 1.1 Corpus (target ≥ 100 docs, ~3–5k pages)

| Category | Count | Why it's needed |
|---|---|---|
| Research papers (arXiv) | 30 | Charts with figure captions, axis text, multi-column layout |
| Financial / annual reports | 20 | Dense tables, KPI charts |
| Government / statistical reports | 15 | Infographics, mixed charts |
| Scanned / image-only PDFs | 10 | OCR path |
| Technical manuals / datasheets | 10 | Diagrams with labels, spec tables |
| **PPTX decks** | 10 | Native chart data is readable via python-pptx |
| **Dashboards** (PDF exports / PNG screenshots) | 5–10 | KPI tiles, charts (OCR only) |

Benchmarks to borrow gold QA from: SlideVQA, ChartQA, DocVQA, MMLongBench-Doc, FinanceBench, ViDoRe.

Supported inputs: `pdf` (digital + scanned), `pptx`, `png/jpg`, `docx`, `xlsx` (optional).

### 1.2 Manifest (`data/manifest.csv`)
`doc_id, filename, type, source_url, license, pages, has_charts, has_tables, has_images, is_scanned, domain`

### 1.3 Ground-truth QA (`qa_items` table, exportable as JSONL)
300–500 questions, ≥ 50 per type: `text`, `table`, `chart`, `image/diagram`, `multi_page`, `cross_doc`, `unanswerable`.
Fields: `qid, question, gold_answer, answer_type, gold_doc_ids, gold_pages, evidence_modality, difficulty`.
Build: Gemini generates candidates from the extracted page text → human verification in the UI → frozen `qa_v1`.

---

## 2. Ingestion / parsing

| Step | Tools |
|---|---|
| PDF text + layout | PyMuPDF; Docling for layout, tables and figure regions |
| OCR (scanned pages, dashboards, text inside raster figures) | RapidOCR / EasyOCR (CPU or GPU) |
| Tables | Docling TableFormer → Markdown |
| PPTX | python-pptx: text, notes, tables and **native chart series data** |
| Page images | Rasterized for UI preview only (not used for retrieval) |
| Chunking | fixed, recursive, semantic, element-aware (configurable) |

### 2.1 Charts and images without vision models
Each figure becomes a **figure-context document** made of:
- its caption ("Figure 3: …"),
- vector text inside the chart (axis labels, legends, data labels; PyMuPDF reads these in digital PDFs),
- OCR text for raster figures,
- the paragraphs that reference it ("as shown in Fig. 3, …"),
- the underlying data, for PPTX/XLSX charts.

Expected limitation: questions that need visual reasoning (trends, bar heights without data labels) will score lower. Measuring that gap is one of the evaluation outputs.

Every element is stored with `doc_id, page, bbox, element_type (text|table|figure|caption|slide_chart), text`.

---

## 3. RAG approaches: `RAG_TYPE` switch

Default in `backend/app/config.py` (`RAG_TYPE`), overridable by the env var and per query / eval run.

| RAG_TYPE | Description |
|---|---|
| `naive` | Fixed chunks, dense embeddings (bge-m3), top-k |
| `hybrid` | Dense + sparse/BM25 in Qdrant, fused with RRF |
| `hybrid_rerank` | `hybrid` + cross-encoder (bge-reranker-v2-m3) |
| `parent_child` | Small chunks retrieved, parent section returned |
| `query_rewrite` | Multi-query / HyDE expansion, then hybrid_rerank |
| `element_aware` | Separate indexes for text / tables / figure-context docs, routed and fused |
| `graph_rag` (optional) | Entity graph (LightRAG-style) |
| `agentic` (optional) | Corrective loop: grade the context, re-query |

### Models
| Role | Default | Switch |
|---|---|---|
| Embeddings | `BAAI/bge-m3` (local) | `EMBED_MODEL` |
| Reranker | `BAAI/bge-reranker-v2-m3` (local) | `RERANK_MODEL` |
| Generator | `Qwen/Qwen3-4B-Instruct-2507`, 4-bit (local) | `GENERATOR_PROVIDER=local\|gemini` |
| Judge + QA generation | Gemini (`GEMINI_MODEL`, free tier) | — |

The Gemini free tier is rate-limited, so judge calls are throttled (`GEMINI_RPM`) and cached in Redis and Postgres. A re-run never pays twice for the same (question, answer, context).

---

## 4. Evaluation strategies

**Retrieval** (page and doc level vs. `gold_pages`): Hit@k, Recall@k, Precision@k, MRR, nDCG@k (k = 1, 3, 5, 10).

**Generation**
- Deterministic: exact match, token-F1, ANLS, numeric match with ±1–2 % tolerance.
- Gemini judge: correctness 1–5, faithfulness (claims supported by context), answer relevancy, context precision/recall (RAGAS-style prompts).
- Citation accuracy: cited page ∈ gold pages.
- Refusals: correct refusal on `unanswerable`, false-refusal rate on answerable questions.

**System**: latency p50/p95 per stage, tokens, indexing time, index size, peak VRAM, cache hit rate.

**Analysis**: slice by modality (text/table/chart/image) and doc type · bootstrap 95 % CIs and paired tests between RAG types · failure attribution (retrieval miss vs. parse miss vs. generation error).

---

## 5. Architecture

```
React (Vite + TS) ──► FastAPI (envPyTorch, GPU) ──► Postgres 18 (local)  docs, elements, QA, runs, results
                          │                    ├──► Qdrant (Docker)     dense + sparse vectors per RAG_TYPE collection
                          │                    └──► Redis (Docker)      caches, job queue, progress pub/sub
                          └── worker (arq): ingest / index / eval jobs
```

Redis keys: `emb:{model}:{sha}`, `ret:{rag_type}:{cfg}:{sha}`, `llm:{model}:{sha}`, `judge:{model}:{sha}`, `job:{id}`.

API (initial): `/health`, `/config`, `/documents` (upload, list, pages), `/ingest`, `/query`, `/query/compare`, `/qa-sets`, `/eval/runs` (+ SSE stream), `/eval/compare`.

Frontend pages: Corpus · Playground (side-by-side RAG types) · QA Sets (verify) · Eval Runs · Leaderboard · Question Inspector.

---

## 6. Phases
1. **Infra**: compose (redis, qdrant), FastAPI skeleton, config + `RAG_TYPE`, Postgres models, Redis cache, `/health`.
2. Corpus download + manifest, parsing pipeline (incl. figure-context docs).
3. Text RAG types + indexing.
4. QA generation (Gemini) + verification.
5. Eval engine + metrics.
6. React frontend.
7. Optional: graph_rag, agentic.
