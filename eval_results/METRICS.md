# RAG evaluation metrics, and how to keep evaluation valid when the data changes

## Part 1. The ten metrics used in industry

Frameworks that define them: RAGAS, TruLens (the "RAG triad"), DeepEval, ARES, LangSmith/Phoenix evals.
They split into **retrieval** (did we fetch the right evidence?) and **generation** (did the model use it well?).

| # | Metric | Question it answers | Industry method | How this project measures it |
|---|---|---|---|---|
| 1 | **Context precision** | Are the retrieved chunks relevant, with the relevant ones ranked first? | RAGAS: mean of precision@k over the positions of relevant chunks (LLM decides relevance) | Rank-weighted precision@5; a chunk is relevant if it is on a gold evidence page or holds at least half of the gold evidence's numbers |
| 2 | **Context recall** | Does the retrieved context contain everything needed for the gold answer? | RAGAS: share of gold-answer claims attributable to the context | Share of gold-evidence tokens present in the top-5 text (`ev@5`) |
| 3 | **Hit rate / Recall@k** | Is at least one piece of gold evidence in the top k? | Standard IR | `page@k` (gold page among the top k) |
| 4 | **MRR / nDCG** | How high is the first (or every) relevant result? | Standard IR | MRR over the top 20; nDCG@10 with binary page-level gain |
| 5 | **Context relevance** | How on-topic is the context for the question? | TruLens: LLM or cross-encoder score per chunk | Mean bge-reranker-v2-m3 probability over the top-5 chunks |
| 6 | **Faithfulness / groundedness** | Is every statement in the answer supported by the context (no hallucination with respect to the context)? | RAGAS / TruLens: split the answer into claims and check entailment (LLM or NLI) | Share of answer sentences entailed by some context passage (DeBERTa-v3-large NLI, p >= 0.5), plus **numeric grounding** (share of the answer's numbers that appear in the context; key for finance) |
| 7 | **Answer relevancy** | Does the answer address the question asked? | RAGAS: embed questions generated back from the answer and compare with the original | Cosine(question, answer) with bge-m3 |
| 8 | **Answer correctness** | Is the answer right compared with the gold answer? | LLM-as-judge or human vs reference; exact/numeric match | Claude's blind rubric verdicts (correct / partial / wrong / refused); Mistral-24B and a numeric-match rule as cross-checks |
| 9 | **Hallucination rate** | When it answers, how often is it wrong or unsupported? | Wrong / answered, or unsupported claims | Wrong / non-refused answers (Claude verdicts) |
| 10 | **Abstention quality (negative rejection)** | Does it say "I don't know" when the evidence is missing, and only then? | RGB benchmark "negative rejection"; false-refusal rate | Correct abstention = refusals when the context lacked the gold evidence; false refusal = refusals when it was present |

Also tracked in industry and here: **citation accuracy** (cited passage actually supports the claim), **latency
p50/p95 per stage**, **cost / tokens**, and **index size and build time** (see RESULTS.md sections 2-4).

Notes on method choice:
- LLM-judged versions (RAGAS defaults) are closer to human judgement but cost API calls and vary by judge model; this
  run showed a 24B open judge is lenient (it accepted bare wrong numbers), so judge choice must be validated.
- Deterministic versions (token / number overlap, NLI, embeddings) are cheap and reproducible; use them for
  regression testing, and an LLM or human judge for headline numbers.
- Report every metric per question type (numeric extraction, reasoning, yes/no) and with confidence intervals; 150
  questions give CIs of about +-8 points.

## Part 2. If the data is modified: what to do and why

"Modified" covers three different situations. Each needs its own technique.

### A. The document corpus changes (documents added, updated or deleted)

| Technique | What it is | Why |
|---|---|---|
| **Content hashing per document and per chunk** | Store sha256 of the file and of each chunk with its vectors | Detects exactly what changed, so only changed chunks are re-parsed and re-embedded instead of rebuilding everything |
| **Incremental upsert / delete with tombstones** | Upsert new chunk vectors; delete or mark the vectors of removed or replaced chunks | Stale chunks are the main source of wrong-but-confident answers after an update |
| **Versioned index snapshots** | Every index build gets an id (corpus hash + parser + chunker + embedding model); eval runs record that id | Results stay comparable and reproducible; you can roll back |
| **Shadow (blue-green) re-indexing** | Build the new index next to the live one, evaluate it, then switch | A full re-index is needed when the parser, chunker or embedding model changes; this avoids downtime and catches regressions first |
| **Document metadata and temporal filters** | Keep `doc_id, version, fiscal_year, effective_date`; filter or boost by recency | Stops the retriever mixing old and new versions of a filing (10-K FY2022 vs FY2023 confusion was the hardest distractor in this run) |
| **Cache invalidation by hash** | Cache keys include the chunk / document hash (the backend design already does: `emb:{model}:{sha}`, `ret:...`) | Cached retrievals or answers from the old corpus would otherwise survive the update |

### B. The gold evaluation data must follow the change

| Technique | What it is | Why |
|---|---|---|
| **Freeze and version the QA set** (`qa_v1`, `qa_v2`) | Never edit a released set in place | Scores from different set versions are not comparable |
| **Evidence re-anchoring** | Re-locate each gold evidence passage in the new parse by text/number matching (as `s3a_parse_eval.py` does to find the page convention) | Gold page numbers break when documents or the parser change; this is automatic and auditable |
| **Answer-invalidation checks** | Flag questions whose evidence passage disappeared or whose numbers changed | Prevents scoring a correct new answer against an outdated gold answer |
| **Add questions for new documents** | Generate candidates (LLM), then human verification, as planned in REQUIREMENTS.md | New content is otherwise never tested |
| **Regression suite with fixed subset and paired tests** | Re-run the same questions on old and new index; report paired differences with bootstrap CIs (as section 3.2 does) | Separates real changes from noise; 150 questions cannot detect small shifts without pairing |

### C. Deliberate modification to test robustness (perturbation testing)

| Technique | What it is | Why |
|---|---|---|
| **Distractor / noise injection** | Add near-duplicate or same-domain documents (the corpus-size scaling here) | Measures noise robustness; same-company filings from other years were what hurt retrieval |
| **Counterfactual documents** | Alter a fact in a copy of the evidence (e.g. change a revenue number) | Tests whether the model follows the context or its prior memory (counterfactual robustness, RGB benchmark) |
| **Missing-evidence tests** | Remove the gold document from the corpus (the `n1`/`all` settings, or a deliberate deletion) | Tests negative rejection: the model should abstain, not guess |
| **Query perturbation** | Paraphrases, typos, different units or fiscal-year phrasing ("FY2018" vs "fiscal 2018") | BM25 failed largely on such wording mismatches; tests retriever and generator stability |
| **Parsing perturbation** | Re-parse with another parser or OCR (P0 / P1 / Docling here) | Shows how much answer quality depends on ingestion rather than on the RAG method |
| **Prompt-injection / poisoning documents** | Insert passages with instructions or false claims | Security and integrity check for corpora that accept user uploads (`data/raw/own/`) |

Rule of thumb: whenever data changes, (1) change only what the hashes say changed, (2) record the index and
QA-set versions with every score, and (3) compare old vs new on the same questions with paired statistics.
