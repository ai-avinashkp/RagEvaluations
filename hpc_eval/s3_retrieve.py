"""Stage 3: retrieval on the 150 FinanceBench questions for every index config, RAG type and corpus size.

Corpus-size scaling: for each question the searchable corpus is its gold filing(s) plus N-|gold| distractor
documents drawn at random (seeded per question, N and seed) from all other documents: N = 1, 4, 16, 64 (3 seeds
each above 1), all FinanceBench filings (`fb_all`), and the whole corpus (`all`). The same questions are scored at
every size, so the curves are paired. `cmp` = the FinanceBench filings Docling covered, for the parser comparison
(only questions whose gold filings are all covered).
Restricting the corpus is a mask over one index; BM25 IDF therefore comes from the config's full corpus (a small
approximation, noted in the report).

RAG types: dense, bm25, hybrid (RRF of dense and BM25 top-100), hybrid_rerank (hybrid top-50 re-scored by
bge-reranker-v2-m3); element_aware and element_aware_rerank on *_el configs (separate text / table / figure
rankings fused by RRF); parent_child on rv_w100 (100-word children ranked by hybrid, their page returned).

Output per config: results/retrieval/<config>.json.gz = {metrics rows, top-20 rankings, latency}
"""
import os
import random
import time

import numpy as np
import torch

from common import INDEX, PARSED, RESULTS, exit_if_stopped, load_fb_questions, log, mark_done, read_json, write_json
from models import BM25, DEVICE, Embedder, Reranker, rrf, tokenize, tokenize_stem

KS = (1, 3, 5, 10, 20)
TOP = 20
SEEDS = (0, 1, 2)
SIZES = (1, 4, 16, 64)
RERANK_ALL_LEVELS = {"plain_w250", "rv_w250", "rv_el"}  # other configs rerank only at all / fb_all / cmp
# Corrective variants (2026-11-25): RAG_VARIANT names the output folder results/retrieval_<variant>/;
# RERANK_MAXLEN raises the reranker's token limit; BM25_MODE=stem uses tokenize_stem; RAG_CONFIGS / RAG_LEVELS
# restrict what is run.
VARIANT = os.environ.get("RAG_VARIANT", "")
RERANK_MAXLEN = int(os.environ.get("RERANK_MAXLEN", "512"))
BM25_STEM = os.environ.get("BM25_MODE", "") == "stem"
ONLY_CONFIGS = set(filter(None, os.environ.get("RAG_CONFIGS", "").split(",")))
ONLY_LEVELS = set(filter(None, os.environ.get("RAG_LEVELS", "").split(",")))


def norm_tokens(text: str) -> set[str]:
    return {t.replace(",", "") for t in tokenize(text)}


def level_specs(config: str, has_cmp: bool) -> list[tuple[str, int]]:
    if config.startswith("dl_"):
        return [("cmp", 0)]
    specs = [("n1", 0)] + [(f"n{n}", s) for n in SIZES[1:] for s in SEEDS] + [("fb_all", 0), ("all", 0)]
    return specs + ([("cmp", 0)] if has_cmp else [])


def allowed_docs(q: dict, level: str, seed: int, all_docs: list[str], fb_docs: set[str], cmp_docs: set[str]):
    gold = set(q["gold_docs"])
    if level == "all":
        return set(all_docs)
    if level == "fb_all":
        return set(fb_docs)
    if level == "cmp":
        return set(cmp_docs) if gold <= cmp_docs else None
    n = int(level[1:])
    pool = [d for d in all_docs if d not in gold]
    rng = random.Random(f"{q['qid']}|{n}|{seed}")
    return gold | set(rng.sample(pool, max(n - len(gold), 0)))


def metrics(units: list[tuple[str, int, str]], gold_docs: set, gold_pages: set, ev_tokens: set) -> dict:
    m = {}
    first_page = next((r for r, (d, p, _) in enumerate(units) if (d, p) in gold_pages), None)
    for k in KS:
        top = units[:k]
        m[f"doc@{k}"] = float(any(d in gold_docs for d, _, _ in top))
        m[f"page@{k}"] = float(any((d, p) in gold_pages for d, p, _ in top))
        if k in (5, 10) and ev_tokens:
            got = set().union(*(norm_tokens(t) for _, _, t in top)) if top else set()
            m[f"ev@{k}"] = len(ev_tokens & got) / len(ev_tokens)
    m["rr"] = 0.0 if first_page is None else 1.0 / (first_page + 1)
    return m


def topk_within(scores: np.ndarray, idx: np.ndarray, k: int) -> list[int]:
    if len(idx) <= k:
        return idx[np.argsort(-scores[idx])].tolist()
    part = idx[np.argpartition(-scores[idx], k)[:k]]
    return part[np.argsort(-scores[part])].tolist()


def run_config(config: str, questions, embedder, reranker, global_docs, fb_docs, cmp_docs, offset) -> dict:
    chunks = read_json(INDEX / config / "chunks.json.gz")
    dense = torch.from_numpy(np.load(INDEX / config / "dense.npy")).to(DEVICE)
    texts = [c["text"] for c in chunks]
    chunk_doc = np.array([c["doc_id"] for c in chunks])
    kinds = np.array([c["kind"] for c in chunks])
    doc_chunks: dict[str, np.ndarray] = {}
    for d in np.unique(chunk_doc):
        doc_chunks[d] = np.flatnonzero(chunk_doc == d)
    bm25 = BM25(texts, tokenizer=tokenize_stem if BM25_STEM else None)

    # page texts for parent_child units
    page_text = {}
    if config == "rv_w100":
        for f in sorted((PARSED / "ragevals").glob("*.json.gz")):
            doc = read_json(f)
            for e in doc["elements"]:
                key = (doc["doc_id"], e["page"])
                page_text[key] = page_text.get(key, "") + "\n" + e["text"]

    qtexts = [q["question"] for q in questions]
    qvec, _ = embedder.encode(qtexts)
    qvec_t = torch.from_numpy(qvec).to(DEVICE)
    dense_scores = (qvec_t @ dense.T).float().cpu().numpy()
    bm25_scores = np.stack([bm25.scores(t) for t in qtexts])

    # latency per query at full size (batch 1), measured on this config's whole index
    lat = {"dense_ms": [], "bm25_ms": [], "embed_ms": [], "rerank50_ms": []}
    for qi, t in enumerate(qtexts[:60]):
        t0 = time.perf_counter(); v, _ = embedder.encode([t]); lat["embed_ms"].append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        s = torch.from_numpy(v).to(DEVICE) @ dense.T
        torch.topk(s, 100).indices.cpu()
        lat["dense_ms"].append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter(); np.argpartition(-bm25.scores(t), 100)[:100]
        lat["bm25_ms"].append((time.perf_counter() - t0) * 1e3)
        if reranker is not None and qi < 30:
            cand = np.argsort(-dense_scores[qi])[:50]
            t0 = time.perf_counter(); reranker.score([(t, texts[j]) for j in cand])
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            lat["rerank50_ms"].append((time.perf_counter() - t0) * 1e3)
    latency = {k: {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)), "n": len(v)}
               for k, v in lat.items() if v}
    latency.update(chunks=len(chunks), bm25_build_s=bm25.build_seconds)

    gold = []
    for q in questions:
        gp = {(e["doc_id"], e["page_raw"] + offset) for e in q["evidence"]}
        ev = set().union(*(norm_tokens(e["text"]) for e in q["evidence"]))
        gold.append((set(q["gold_docs"]), gp, ev))

    rerank_cache: dict[tuple[int, int], float] = {}

    def rerank(pending: dict[int, list[int]]) -> dict[int, list[int]]:
        need = sorted({(qi, j) for qi, js in pending.items() for j in js if (qi, j) not in rerank_cache})
        if need:
            scores = reranker.score([(qtexts[qi], texts[j]) for qi, j in need])
            rerank_cache.update(zip(need, scores.tolist()))
        return {qi: sorted(js, key=lambda j: -rerank_cache[(qi, j)]) for qi, js in pending.items()}

    is_el, is_pc = config.endswith("_el"), config == "rv_w100"
    rows, rankings = [], {}
    for level, seed in level_specs(config, bool(cmp_docs)):
        if ONLY_LEVELS and level not in ONLY_LEVELS:
            continue
        allowed_idx: dict[int, np.ndarray] = {}
        for qi, q in enumerate(questions):
            docs = allowed_docs(q, level, seed, global_docs, fb_docs, cmp_docs)
            if docs is None:
                continue
            parts = [doc_chunks[d] for d in docs if d in doc_chunks]
            if parts:
                allowed_idx[qi] = np.concatenate(parts)
        ranked: dict[str, dict[int, list]] = {t: {} for t in ("dense", "bm25", "hybrid")}
        hyb50, el50 = {}, {}
        for qi, idx in allowed_idx.items():
            d100 = topk_within(dense_scores[qi], idx, 100)
            b100 = topk_within(bm25_scores[qi], idx, 100)
            hyb = rrf([d100, b100])
            ranked["dense"][qi], ranked["bm25"][qi], ranked["hybrid"][qi] = d100[:TOP], b100[:TOP], hyb[:TOP]
            hyb50[qi] = hyb[:50]
            if is_el:
                per_kind = []
                for kind in ("text", "table", "figure"):
                    kidx = idx[kinds[idx] == kind]
                    if len(kidx):
                        per_kind.append(rrf([topk_within(dense_scores[qi], kidx, 50),
                                             topk_within(bm25_scores[qi], kidx, 50)])[:30])
                el50[qi] = rrf(per_kind)[:50]
        do_rerank = reranker is not None and (config in RERANK_ALL_LEVELS or level in ("all", "fb_all", "cmp"))
        if do_rerank:
            ranked["hybrid_rerank"] = {qi: v[:TOP] for qi, v in rerank(hyb50).items()}
        if is_el:
            ranked["element_aware"] = {qi: v[:TOP] for qi, v in el50.items()}
            if do_rerank:
                ranked["element_aware_rerank"] = {qi: v[:TOP] for qi, v in rerank(el50).items()}

        for rag_type, per_q in ranked.items():
            for qi, ids in per_q.items():
                units = [(chunks[j]["doc_id"], chunks[j]["page"], texts[j]) for j in ids]
                rows.append({"config": config, "level": level, "seed": seed, "rag_type": rag_type,
                             "qid": questions[qi]["qid"], **metrics(units, *gold[qi])})
                rankings[f"{level}|{seed}|{rag_type}|{questions[qi]['qid']}"] = ids
        if is_pc:
            for qi, idx in allowed_idx.items():
                pages = []
                for j in rrf([topk_within(dense_scores[qi], idx, 200), topk_within(bm25_scores[qi], idx, 200)]):
                    key = (chunks[j]["doc_id"], chunks[j]["page"])
                    if key not in pages:
                        pages.append(key)
                    if len(pages) == TOP:
                        break
                units = [(d, p, page_text.get((d, p), "")) for d, p in pages]
                rows.append({"config": config, "level": level, "seed": seed, "rag_type": "parent_child",
                             "qid": questions[qi]["qid"], **metrics(units, *gold[qi])})
                rankings[f"{level}|{seed}|parent_child|{questions[qi]['qid']}"] = [[d, p] for d, p in pages]
        log(f"  {config} {level} s{seed}: {len(allowed_idx)} q, reranked pairs so far {len(rerank_cache)}")
    del dense
    return {"rows": rows, "rankings": rankings, "latency": latency, "rerank_pairs": len(rerank_cache)}


def main() -> None:
    questions = load_fb_questions()
    offset = read_json(RESULTS / "parse_quality.json")["page_offset"]
    base = read_json(INDEX / "rv_w250" / "chunks.json.gz")
    global_docs = sorted({c["doc_id"] for c in base})
    del base
    fb_docs = {d for d in global_docs if d.startswith("fb_")}
    cmp_docs = {f.name[:-len(".json.gz")] for f in (PARSED / "docling").glob("*.json.gz")}
    cmp_docs = {d for d in cmp_docs if not read_json(PARSED / "docling" / f"{d}.json.gz")["error"]} & fb_docs
    log(f"{len(questions)} questions, {len(global_docs)} docs ({len(fb_docs)} FinanceBench), "
        f"docling covers {len(cmp_docs)}; questions in cmp: "
        f"{sum(set(q['gold_docs']) <= cmp_docs for q in questions)}")
    embedder, reranker = Embedder(max_length=512), Reranker(max_length=RERANK_MAXLEN)
    out_dir = RESULTS / (f"retrieval_{VARIANT}" if VARIANT else "retrieval")
    log(f"variant={VARIANT or 'base'} rerank_maxlen={RERANK_MAXLEN} bm25_stem={BM25_STEM} "
        f"configs={sorted(ONLY_CONFIGS) or 'all'} levels={sorted(ONLY_LEVELS) or 'all'}")
    for config_dir in sorted(INDEX.iterdir()):
        config = config_dir.name
        out = out_dir / f"{config}.json.gz"
        if ONLY_CONFIGS and config not in ONLY_CONFIGS:
            continue
        if out.exists() or not (config_dir / "stats.json").exists():
            continue
        t0 = time.monotonic()
        res = run_config(config, questions, embedder, reranker, global_docs, fb_docs, cmp_docs, offset)
        res["seconds"] = time.monotonic() - t0
        write_json(out, res, gz=True)
        log(f"{config}: {len(res['rows'])} metric rows in {res['seconds'] / 60:.1f} min")
        torch.cuda.empty_cache()
        exit_if_stopped("s3_retrieve")
    mark_done(f"s3_retrieve_{VARIANT}" if VARIANT else "s3_retrieve")


if __name__ == "__main__":
    main()
