# RagEvals on the HPC: parsing, ingestion and RAG-scaling evaluation

Started 2026-11-25. Runs entirely on the NITJ H100 HPC, on the **smallest MIG slice (1g.24gb, GPU 4)** only
(`hpc/jobs/rag_eval/allowed_mig.txt`). The laptop only uploads files, watches the job and builds the report.
Python on the HPC is `envs/c1` (the HPC copy of the laptop's envPytorch: Python 3.10, torch 2.11 cu128). Two venvs
are layered over it (`envs/rag`, `envs/rag_dl`), and `c1` itself is never modified.

Standalone by design: no Postgres, Redis, Qdrant or Docker on the HPC. Parsers are imported straight from
`backend/app/ingest`, and indexes are in-memory (torch fp16 matmul for dense, scipy sparse BM25).

## Data
- Corpus: the 100 docs of `data/manifest.csv` minus its 15 FinanceBench rows, plus **all 84 FinanceBench filings**
  (`raw/financebench_all/`, downloaded on the HPC). That gives about 170 documents.
- Questions: all **150 FinanceBench open-source questions** with gold filing, gold page and the human-selected
  evidence passage. The other documents have no QA; they serve as distractors.

## Stages (`run_all.sh`, resumable, one slice)
| Stage | What it measures |
|---|---|
| `s1_parse.py` | P0 plain PyMuPDF text vs P1 the project's parser (layout blocks, tables, figure regions, RapidOCR, figure-context docs): s/page per category, element yield, OCR pages, errors |
| `s1b_docling.py` | P2 Docling (GPU layout + TableFormer) on the FinanceBench filings, within a 150-min budget, most-asked filings first |
| `s3a_parse_eval.py` | Extraction fidelity: share of the gold evidence's numbers and words recovered on the gold page / in the document, per parser. Also decides FinanceBench's page-number convention from the data |
| `s2_index.py` | Chunking × parser index configs (`plain_w250`, `rv_w100/250/500`, `rv_el`, `dl_w250`, `dl_el`): bge-m3 embedding throughput, index sizes, BM25 build time, VRAM |
| `s3_retrieve.py` | dense / bm25 / hybrid (RRF) / hybrid_rerank (bge-reranker-v2-m3) / element_aware(_rerank) / parent_child. Metrics: page@k, doc@k, MRR, evidence-token recall. **Corpus-size scaling**: gold filing + N−1 random distractors, N = 1, 4, 16, 64 (3 seeds), 84 FinanceBench filings, whole corpus, with the same questions at every N. Parser comparison on the Docling-covered subset. Per-stage query latency |
| `s4_systems.py` | Index scaling past the real corpus (synthetic, latency and memory only): exact GPU search up to 4M vectors, FAISS HNSW build/latency/recall up to 300k, BM25 up to 1M chunks |
| `s5_generate.py` | Generator-size scaling, Qwen3 0.6B / 1.7B / 4B / 8B (thinking off) + Qwen3-4B-Instruct-2507, each closed-book / oracle evidence / RAG top-5. For the default generator: k = 1/3/10, corpus N = 1/16, naive dense, element-aware |
| `report.py` (laptop) | Tables with 95% bootstrap CIs, paired differences, figures → `../eval_results/RESULTS.md` |

## Known limits (stated in the report too)
- BM25 IDF for a restricted corpus comes from the config's full corpus (the mask approximation).
- Answer scoring (user's choice 2026-11-25, "option 2"): **Claude is the main judge**. It scores the core grid (5 models x
  closed/oracle/rag5 = 2,250 answers) blind, from `judge_prep.py` batches, with the rubric in `judge_rubric.md`, and
  writes verdicts to `eval_results/judge/claude/`. **Gemini** (`judge_gemini.py`) scores a stratified 300-item sample
  with the same rubric to check agreement (Cohen's kappa). The deterministic scorer (number within 2%, token F1) is
  reported alongside. The extra settings (k, N, naive, element-aware) keep deterministic scoring only.
- Chart / image questions are not evaluated: no gold QA exists yet for the arXiv / World Bank / OWID documents.
- P0/P1 parse timings come from 6 parallel workers on 8 cores; Docling has the GPU slice. Speeds are per-worker wall
  times, not isolated single-core numbers.
- Generator weights are deleted after use (`RAG_DELETE_GENERATORS=1`), because /Data3 is 96% full and shared.

## Commands (laptop)
```
python hpc/submit.py rag_eval "bash /Data3/$USER/rag/code/run_all.sh" --min-gb 20 --wall-min 1440 --ncpus 8 --mem 32gb --resub 5
python hpc/submit.py --stop rag_eval          # safe stop
```
