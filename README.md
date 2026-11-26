# RagEvaluations

**How much do parsing, retrieval method, corpus size and model size each matter in a RAG system?**
This repo measures that end to end on real financial filings, on a single small GPU slice (1g.24gb MIG of an H100).

It contains two parts:

1. **`hpc_eval/`**: the evaluation pipeline that produced every number below (parsing → indexing → retrieval →
   generation → judging → industry metrics), run as resumable batch jobs.
2. **`backend/`**: a FastAPI service (Postgres + Redis + Qdrant) with switchable RAG types (`RAG_TYPE`).
   It is at phase 2 (ingestion works; see [REQUIREMENTS.md](REQUIREMENTS.md) for the full design).

Full result tables: [eval_results/RESULTS.md](eval_results/RESULTS.md).
Metric definitions and what to do when the data changes: [eval_results/METRICS.md](eval_results/METRICS.md).

---

## TL;DR

| Question | Answer from this run |
|---|---|
| Does a fancy parser help? | **Not here.** Plain PyMuPDF text was the fastest (0.002 s/page) *and* gave the best retrieval. Docling was close; the custom parser was worse, and about half of its gap turned out to be a measurement artefact (reranker truncation). |
| What helps retrieval most? | **A cross-encoder reranker.** Hybrid + rerank lifted page@5 from 34% (dense only) to 53%. BM25 alone was weak (12%). |
| What happens as the corpus grows? | Accuracy drops from 67% (only the right filing) to 53% (all filings). Off-topic documents cost nothing; **similar documents** (same company, other years) cause the loss. |
| Is retrieval or the LLM the bottleneck? | **Retrieval.** With the gold page given (oracle), Qwen3-4B answers 59% correctly; with retrieved top-5, 32%. |
| Does a bigger model help? | Up to 4B, a lot (0.6B: 0%, 1.7B: 15%, 4B: 59% oracle). 8B was **not** better than 4B on this task. |
| Can you trust an LLM judge? | Only after checking it. An open 24B judge agreed with the primary judge on 86% of items but was clearly lenient (it accepted bare wrong numbers). |

---

## The setup in plain words

A RAG system answers a question in three steps: **find** the relevant passages, **give** them to an LLM, and
**let it answer** from them. Each step can fail in its own way, so each is measured separately.

```
PDFs ──► Parse ──► Chunk ──► Embed / BM25 index ──► Retrieve top-k ──► (Rerank) ──► LLM answer ──► Judge
          │          │                                   │                              │            │
     3 parsers   4 chunk sizes                  5 retrieval methods              5 models     correctness,
                 + element-aware                 6 corpus sizes                  3+ settings  faithfulness,
                                                                                               citations ...
```

- **Questions:** 150 questions from [FinanceBench](https://github.com/patronus-ai/financebench) with gold answers
  and gold evidence pages (e.g. *"What is 3M's FY2018 capital expenditure?"*).
- **Corpus:** the 84 SEC filings those questions refer to (about 12,000 pages), plus about 85 distractor documents
  (arXiv papers, World Bank reports including scanned ones, slide decks, chart images).
- **Parsers:**
  `P0` plain PyMuPDF text;
  `P1` the project parser (PyMuPDF + RapidOCR + "figure-context" elements for charts);
  `P2` Docling (layout model, tables to Markdown, GPU).
- **Retrieval:** bge-m3 dense, BM25, hybrid (reciprocal rank fusion), hybrid + bge-reranker-v2-m3, element-aware,
  parent-child.
- **Generators:** Qwen3 0.6B / 1.7B / 4B / 8B (thinking off) and Qwen3-4B-Instruct-2507, in three settings:
  `closed` (no context), `oracle` (the gold page) and `rag5` (top-5 retrieved chunks).
- **Judging:** 2,250 answers graded blind (model and setting hidden, order shuffled) as correct / partial / wrong /
  refused with a fixed rubric ([hpc_eval/judge_rubric.md](hpc_eval/judge_rubric.md)). The primary grades are from
  Claude used as an LLM judge. As cross-checks, Mistral-Small-24B (open weights, run on the same GPU slice) judged
  all 2,250 answers and a deterministic number-match rule scored the numeric ones.
- **Statistics:** every number has a 95% bootstrap CI; comparisons are paired on the same questions. With 150
  questions, a CI is about ±8 points, so small differences are not claimed.

---

## Headline results

### 1. Parsing and ingestion (84 filings, 12,013 pages)

| Parser | Speed (s/page) | Gold numbers recovered on the gold page | Best page@5 (hybrid + rerank) |
|---|---|---|---|
| Plain PyMuPDF | **0.002** | **100.0%** | **53.3%** |
| Docling (GPU) | 0.48 | 99.4% | 45.3% |
| Project parser | 0.24 | 98.3% | 36.7% → **44.7%** with a 1,024-token reranker |

### 2. Retrieval (whole corpus, page@5 = gold page among the top 5)

| Method | page@5 | MRR | Context precision@5 | Query latency |
|---|---|---|---|---|
| BM25 | 12.0 | 10.4 | 11.9 | ~1 ms |
| Dense (bge-m3) | 34.0 | 25.4 | 27.0 | ~5 ms + 17 ms embed |
| Hybrid (RRF) | 24.7 | 19.7 | 21.4 | ~6 ms |
| **Hybrid + rerank** | **53.3** | **37.1** | **39.9** | ~0.5 s (50 candidates) |

### 3. Scaling with corpus size (page@5, plain parser, hybrid + rerank)

| Documents searched | 1 (gold filing) | 4 | 16 | 64 | 84 filings | all 170 docs |
|---|---|---|---|---|---|---|
| page@5 | 66.7 | 66.4 | 64.9 | 59.8 | 53.3 | 53.3 |

Exact GPU search stays fast well beyond this corpus: 2 M vectors in 12 ms per query (fp16, 3.8 GB).

### 4. Answers (judged correct, %)

| Model | Closed book | Oracle (gold page) | RAG top-5 |
|---|---|---|---|
| Qwen3-0.6B | 0.0 | 0.0 | 4.0 |
| Qwen3-1.7B | 2.0 | 14.7 | 11.3 |
| **Qwen3-4B** | 14.0 | **58.7** | **32.0** |
| Qwen3-4B-Instruct-2507 | 13.3 | 47.3 | 29.3 |
| Qwen3-8B | 16.7 | 50.7 | 30.7 |

### 5. Industry metrics (RAGAS / TruLens style), Qwen3-4B with RAG top-5

| Faithfulness (NLI) | Numeric grounding | Answer relevancy | Citation accuracy | Hallucination | Correct abstention | False refusal |
|---|---|---|---|---|---|---|
| 61.8 | 90.5 | 76.6 | 39.8 | 39.4 | 50.0 | 19.1 |

Numbers in the answers are mostly copied from the context (90%), yet 39% of non-refused answers are still wrong:
the model copies the **wrong** number from a nearby row, year or company.

---

## Trade-offs

| Choice | Option A | Option B | What we saw |
|---|---|---|---|
| **Parser** | Plain text: ~100× faster, no GPU | Layout-aware (Docling): tables kept as Markdown | For text-and-table filings, plain text won. Layout parsing pays off for scanned pages, charts and complex tables, at 100–200× the cost. |
| **Reranker** | Skip it: 5 ms queries | Cross-encoder on 50 candidates: ~0.5 s | +19 points page@5 over dense alone, the largest single gain. Its token limit matters: 512 tokens silently cut long, table-rich chunks. |
| **Chunk size** | Small (100 words): precise, more vectors | Large (500 words): more context per hit | 250 words was a good middle; 500 words raised context recall but not page@5; 100 words doubled the index for no gain. |
| **Element-aware chunking** | One chunk per table / paragraph | Fixed windows | Element chunks were worse here: tiny table fragments lose their headers and years. |
| **BM25 in the hybrid** | Adds exact-term matching | Can dilute a good dense ranking | Without a reranker, adding BM25 *hurt* (34 → 25). With a reranker, the wider candidate pool helped. Stemming added only 1–2 points. |
| **Model size** | 4B: fits easily, fast | 8B: 2× memory | 8B was not better than 4B here (CIs overlap). Retrieval quality limited answers more than model size did. |
| **Top-k context** | k = 1–3: short prompts | k = 10: more recall | k = 5–10 best (number-match 33–34% vs 20% at k = 1), at the cost of longer prompts and more VRAM (10 → 21 GB). |
| **Judge** | Rule-based (number match): free, reproducible | LLM judge: handles wording, units, reasoning | The rule agreed with the LLM judge on 86% of numeric items. Use rules for regression tests, a checked LLM judge for headline numbers. |
| **Hardware** | Smallest MIG slice (1g.24gb) | Full GPU | Everything, including a 24B 4-bit judge, ran on 24 GB. Cost: small batches and slow generation, and waiting for a free slice took longer than the compute. |

---

## What I learned

1. **Check the measurement before believing a gap.** The custom parser first looked 16 points worse. Half of that
   came from the reranker truncating its longer chunks at 512 tokens, not from parsing quality.
2. **Retrieval is the bottleneck, not the LLM.** The same 4B model goes from 59% (gold page) to 32% (retrieved
   pages). Improving the retriever is worth more than a bigger model.
3. **Rerankers are the best value in RAG.** One cross-encoder gave more than every parser and chunking change
   combined.
4. **Hard negatives are what hurt at scale.** Adding unrelated documents cost nothing; adding other filings of the
   same company and nearby years did. Metadata filters (company, fiscal year) fix this better than a better embedder.
5. **Simple can beat sophisticated.** Plain PyMuPDF beat a layout model on digital financial PDFs. Use heavy
   parsers where they are needed (scans, charts), not everywhere.
6. **Grounded is not the same as correct.** 90% numeric grounding but 39% wrong answers: the model copies a number
   that *is* in the context, but the wrong one. Faithfulness metrics alone would miss this.
7. **LLM judges must be validated.** The open 24B judge marked 149 answers correct that the primary judge marked
   wrong (9 the other way), often accepting a bare wrong number. Report agreement (Cohen's κ = 0.79 overall,
   0.57 on non-refused answers), not just one judge's score.
8. **Small models refuse rather than hallucinate.** Qwen3-0.6B said "I don't know" to 94–99% of questions. Track
   refusals and false refusals separately from accuracy.
9. **Shared GPUs need defensive jobs.** Another user's process landing on the same slice caused an OOM; jobs need
   checkpoints, OOM back-off and resume, or a long run is lost.

---

## Limitations

- 150 questions: CIs are about ±8 points, so differences under about 5 points are noise.
- One domain (US financial filings). Conclusions about parsers may not hold for scanned or chart-heavy documents.
- The NLI faithfulness model reads at most 512 tokens of context, so faithfulness with full oracle pages is
  underestimated. Oracle citation accuracy is trivially 100%.
- Answers were shown to the judges truncated at 800 characters; a few long step-by-step answers lost their final
  value and were graded partial.
- The primary judge is a single LLM; no human grading.

---

## Repository layout

```
hpc_eval/            evaluation pipeline (stages s1–s7, batch scripts, judge rubric, report builder)
  README.md          design of each stage and how to run it
eval_results/
  RESULTS.md         all result tables (sections 1–7)
  METRICS.md         the 10 industry RAG metrics + techniques for changing data
  raw/               raw JSON outputs, logs, pip freezes of the run
  judge/             blind judging batches and verdicts
backend/             FastAPI service, ingestion and corpus scripts
data/manifest.csv    corpus list with sources and licences
data/qa/             FinanceBench open-source questions
REQUIREMENTS.md      design of the full application
```

## Reproducing the evaluation

The pipeline targets a PBS cluster with MIG slices but runs on any CUDA GPU with 24 GB.

```bash
# Python 3.10, PyTorch 2.x (CUDA). Paths default to /Data3/$USER/rag; override with RAG_BASE and HPC_HOME.
bash hpc_eval/setup_env.sh          # venvs, models, Docling
bash hpc_eval/run_all.sh            # s1 parse → s2 index → s3 retrieve → s4 systems → s5 generate
bash hpc_eval/run_fix.sh            # corrective retrieval variants (reranker 1024 tokens, stemmed BM25)
bash hpc_eval/run_judge.sh          # open-weight judge
bash hpc_eval/run_metrics.sh        # industry metrics (s7)
python hpc_eval/report.py           # builds eval_results/RESULTS.md
```

Every stage writes atomic checkpoints and resumes after interruption. Details: [hpc_eval/README.md](hpc_eval/README.md).

## Running the backend locally

Prerequisites: Python env with PyTorch, Postgres, Docker.

```powershell
copy .env.example .env          # then fill GOOGLE_API_KEY and DATABASE_URL
docker compose up -d qdrant     # add `redis` if you don't already run Redis on :6379
pip install -r backend/requirements.txt python-pptx rapidocr_onnxruntime

cd backend
python -m scripts.init_db                 # create the ragevals database
python -m scripts.download_corpus         # ~100 public docs -> data/raw + data/manifest.csv
python -m scripts.ingest_corpus           # parse into Postgres (elements + figure-context docs)
python -m uvicorn app.main:app --reload   # http://localhost:8000/docs
```

Charts and images are handled without vision models: each figure becomes a *figure-context* element (caption +
text inside the figure from the PDF text layer or OCR + sentences that reference it). PPTX charts contribute their
native data series.

## Data and licences

- FinanceBench questions: Patronus AI, [financebench](https://github.com/patronus-ai/financebench) (CC BY-NC 4.0).
  The filings themselves are public SEC documents and are not included; they are downloaded from the PDF links in the FinanceBench repository.
- Other corpus documents are listed with their source URLs and licences in `data/manifest.csv` and are not included.
- Models: Qwen3 (Apache-2.0), bge-m3 and bge-reranker-v2-m3 (MIT), Mistral-Small-24B-Instruct-2501 (Apache-2.0),
  DeBERTa-v3-large NLI (MIT).
