"""Laptop side (light): aggregate the HPC result files into eval_results/RESULTS.md, CSV tables and figures.

  python report.py [--results ../eval_results/raw]

Reads results/ fetched from the HPC: parse_docs.json, parse_quality.json, retrieval/*.json.gz, systems.json,
generation/*.json, and index stats (index_stats/*.json). Means come with 95% bootstrap CIs over questions (2000
resamples); paired differences resample the same questions for both systems.
"""
import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "eval_results"
RNG = np.random.default_rng(0)
B = 2000


def load(path: Path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def ci(values) -> tuple[float, float, float]:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if not len(v):
        return float("nan"), float("nan"), float("nan")
    boots = v[RNG.integers(0, len(v), (B, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired(a: dict, b: dict) -> tuple[float, float, float, int]:
    keys = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in keys], dtype=float)
    boots = d[RNG.integers(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), len(keys)


def fmt(m, lo, hi, pct=True) -> str:
    s = 100 if pct else 1
    return f"{m * s:.1f} [{lo * s:.1f}, {hi * s:.1f}]" if pct else f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# ---------------------------------------------------------------- answer scoring (deterministic, FinanceBench)
NUM = re.compile(r"-?\(?\$?\s?\d[\d,]*(?:\.\d+)?\)?\s?%?")


def numbers(text: str) -> list[float]:
    out = []
    for m in NUM.findall(text):
        neg = m.strip().startswith("-") or (m.strip().startswith("(") and m.strip().endswith(")"))
        v = re.sub(r"[^\d.]", "", m)
        if v.count(".") > 1 or not v.strip("."):
            continue
        out.append(-float(v) if neg else float(v))
    return out


def refusal(ans: str) -> bool:
    return "i don't know" in ans.lower()[:80] or "i do not know" in ans.lower()[:80]


def score_answer(gold: str, ans: str) -> dict:
    """num_match: the first number of the gold answer appears in the first 300 chars of the answer within 2%
    (also allowing a thousand-fold unit shift). Questions whose gold has no number get token-F1 only."""
    g = numbers(gold)
    head = ans[:300]
    res = {"refused": refusal(ans)}
    if g:
        target = g[0]
        cands = numbers(head)
        ok = any(abs(c * s - target) <= 0.02 * max(abs(target), 1e-9) for c in cands for s in (1, 1e3, 1e-3))
        res["num_match"] = float(ok)
    gt = set(re.findall(r"[a-z0-9]+", gold.lower()))
    at = set(re.findall(r"[a-z0-9]+", head.lower()))
    inter = len(gt & at)
    res["f1"] = 0.0 if not inter else 2 * inter / (len(gt) + len(at))
    yn = gold.strip().lower()[:3]
    if yn in ("yes", "no,", "no.") or gold.strip().lower() in ("yes", "no"):
        res["yesno_match"] = float(head.strip().lower().startswith(gold.strip().lower()[:2]))
    return res


def main(results: Path) -> None:
    OUT.mkdir(exist_ok=True)
    md = ["# RagEvals: HPC evaluation results", ""]
    qa = {}
    for line in open(HERE.parent / "data" / "qa" / "financebench_open_source.jsonl", encoding="utf-8"):
        r = json.loads(line)
        qa[r["financebench_id"]] = r

    # ---------------------------------------------------------------- 1. parsing / ingestion
    docs = load(results / "parse_docs.json")
    md += ["## 1. Parsing and ingestion", ""]
    agg = defaultdict(lambda: defaultdict(float))
    for d in docs:
        a = agg[(d["parser"], d["category"])]
        a["docs"] += 1
        a["pages"] += d["pages"]
        a["seconds"] += d["seconds"]
        a["ocr_pages"] += d["ocr_pages"]
        a["errors"] += bool(d["error"])
        a["chars"] += d["chars"]
        for t, n in d["types"].items():
            a[f"el_{t}"] += n
    rows = []
    for (parser, cat), a in sorted(agg.items()):
        p = max(a["pages"], 1)
        rows.append([parser, cat, int(a["docs"]), int(a["pages"]), f"{a['seconds'] / p:.3f}", f"{p / max(a['seconds'], 1e-9):.1f}",
                     int(a["ocr_pages"]), int(a["errors"]), f"{a['chars'] / p:.0f}",
                     int(a.get("el_table", 0)), int(a.get("el_figure", 0)), int(a.get("el_text", 0) + a.get("el_page", 0))])
    md += ["Per-document wall time inside a worker (P0/P1: 6 CPU worker processes on 8 cores; Docling: GPU slice + 8 threads).", "",
           table(["parser", "category", "docs", "pages", "s/page", "pages/s", "OCR pages", "errors", "chars/page",
                  "tables", "figures", "text el."], rows), ""]

    pq = load(results / "parse_quality.json")
    md += [f"FinanceBench evidence page convention: page = evidence_page_num + {pq['page_offset']} "
           f"(votes {pq['votes']}).", ""]
    by_parser = defaultdict(list)
    for r in pq["rows"]:
        by_parser[r["parser"]].append(r)
    dl_ev = {(r["qid"], r["ev"]) for r in by_parser.get("docling", [])}
    rows = []
    for subset, keep in (("all evidence", None), ("Docling-covered evidence", dl_ev)):
        for parser, rs in sorted(by_parser.items()):
            rs = [r for r in rs if keep is None or (r["qid"], r["ev"]) in keep]
            if not rs:
                continue
            rows.append([subset, parser, len(rs)] + [fmt(*ci([r[k] for r in rs]))
                         for k in ("page_num_recall", "page_word_recall", "doc_num_recall")])
    md += ["Extraction fidelity: share of the numbers / words of FinanceBench's gold evidence passage that the parser "
           "recovers on the gold page (and anywhere in the document). Mean % [95% CI].", "",
           table(["subset", "parser", "n", "numbers on gold page", "words on gold page", "numbers in doc"], rows), ""]

    # ---------------------------------------------------------------- 2. indexing
    stats = [load(p) for p in sorted((results / "index_stats").glob("*.json"))]
    if stats:
        md += ["## 2. Indexing", "", table(
            ["config", "docs", "chunks", "embed s", "chunks/s", "tokens/s", "truncated", "dense MiB", "BM25 MiB", "BM25 build s",
             "peak VRAM GB"],
            [[s["config"], s["docs"], s["chunks"], f"{s['embed_seconds']:.0f}", f"{s['chunks_per_s']:.0f}",
              f"{s['tokens_per_s']:.0f}", s["embed_truncated"], f"{s['dense_bytes'] / 2**20:.0f}",
              f"{s['bm25_bytes'] / 2**20:.0f}", f"{s['bm25_build_seconds']:.1f}", f"{s['peak_vram_gb']:.1f}"]
             for s in stats]), ""]

    # ---------------------------------------------------------------- 3. retrieval
    ret = {p.name[:-len(".json.gz")]: load(p) for p in sorted((results / "retrieval").glob("*.json.gz"))}
    per = defaultdict(dict)  # (config, level, seed, rag_type) -> qid -> row
    for res in ret.values():
        for r in res["rows"]:
            per[(r["config"], r["level"], r["seed"], r["rag_type"])][r["qid"]] = r
    flat_rows = []
    for key, d in per.items():
        for r in d.values():
            flat_rows.append(r)
    with open(OUT / "retrieval_rows.jsonl", "w", encoding="utf-8") as f:
        for r in flat_rows:
            f.write(json.dumps(r) + "\n")

    def summary(config, level, seed, rag_type, metric):
        d = per.get((config, level, seed, rag_type))
        return ci([r.get(metric) for r in d.values()]) if d else None

    md += ["## 3. Retrieval (150 FinanceBench questions)", "",
           "`page@k`: a gold evidence page is among the top-k retrieved units; `doc@k`: the gold filing is; "
           "`MRR`: reciprocal rank of the first gold page (top 20); `ev@5`: share of gold-evidence tokens present in "
           "the top-5 text. Mean % [95% CI].", ""]
    rows = []
    for (config, level, seed, rag_type), d in sorted(per.items()):
        if level != "all":
            continue
        rows.append([config, rag_type, len(d)] + [fmt(*summary(config, level, seed, rag_type, m))
                                                   for m in ("page@1", "page@5", "page@10", "doc@5", "rr", "ev@5")])
    md += ["### 3.1 Whole corpus (all documents)", "",
           table(["config", "RAG type", "n", "page@1", "page@5", "page@10", "doc@5", "MRR", "ev@5"], rows), ""]

    # parser comparison on the Docling-covered subset
    rows = []
    for (config, level, seed, rag_type), d in sorted(per.items()):
        if level != "cmp":
            continue
        rows.append([config, rag_type, len(d)] + [fmt(*summary(config, level, seed, rag_type, m))
                                                   for m in ("page@1", "page@5", "doc@5", "rr")])
    if rows:
        md += ["### 3.2 Parser comparison (corpus = FinanceBench filings Docling covered; same questions)", "",
               table(["config", "RAG type", "n", "page@1", "page@5", "doc@5", "MRR"], rows), ""]
        diffs = []
        for rt in ("dense", "bm25", "hybrid", "hybrid_rerank"):
            for other in ("plain_w250", "dl_w250"):
                a = per.get(("rv_w250", "cmp", 0, rt))
                b = per.get((other, "cmp", 0, rt))
                if a and b:
                    m, lo, hi, n = paired({k: v["page@5"] for k, v in a.items()}, {k: v["page@5"] for k, v in b.items()})
                    diffs.append([rt, f"rv_w250 - {other}", n, f"{m * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]"])
        if diffs:
            md += ["Paired difference in page@5 (percentage points, 95% bootstrap CI):", "",
                   table(["RAG type", "comparison", "n", "delta page@5"], diffs), ""]

    # corpus-size scaling
    levels = ["n1", "n4", "n16", "n64", "fb_all", "all"]
    scaling = {}
    rows = []
    for config in ("plain_w250", "rv_w250", "rv_el", "rv_w100", "rv_w500"):
        for rag_type in ("dense", "bm25", "hybrid", "hybrid_rerank", "element_aware_rerank", "parent_child"):
            cells, curve = [], []
            for lv in levels:
                vals = defaultdict(list)
                for seed in (0, 1, 2):
                    d = per.get((config, lv, seed, rag_type))
                    if d:
                        for qid, r in d.items():
                            vals[qid].append(r["page@5"])
                if not vals:
                    cells.append("")
                    curve.append(None)
                    continue
                m, lo, hi = ci([np.mean(v) for v in vals.values()])
                cells.append(f"{m * 100:.1f}")
                curve.append(m)
            if any(c for c in cells):
                rows.append([config, rag_type] + cells)
                scaling[(config, rag_type)] = curve
    md += ["### 3.3 Corpus-size scaling: page@5 (%) vs number of documents searched", "",
           "N = gold filing(s) + random distractors (mean over 3 seeds for 4/16/64); fb_all = 84 FinanceBench "
           "filings; all = whole corpus.", "", table(["config", "RAG type"] + levels, rows), ""]

    # corrective variants (rag_fix job): reranker 1024 tokens, stemmed BM25
    var_rows = []
    for variant, label in (("retrieval_rr1024", "reranker 1024 tok"), ("retrieval_bm25stem", "BM25 stemmed")):
        vdir = results / variant
        if not vdir.exists():
            continue
        vper = defaultdict(dict)
        for p in sorted(vdir.glob("*.json.gz")):
            for r in load(p)["rows"]:
                vper[(r["config"], r["level"], r["seed"], r["rag_type"])][r["qid"]] = r
        for (config, level, seed, rt), d in sorted(vper.items()):
            base = per.get((config, level, seed, rt))
            if not base or rt not in ("bm25", "hybrid", "hybrid_rerank"):
                continue
            m, lo, hi, n = paired({k: v["page@5"] for k, v in d.items()}, {k: v["page@5"] for k, v in base.items()})
            var_rows.append([label, config, level, rt, n, f"{100 * np.mean([v['page@5'] for v in base.values()]):.1f}",
                             f"{100 * np.mean([v['page@5'] for v in d.values()]):.1f}",
                             f"{m * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]"])
    if var_rows:
        md += ["### 3.5 Corrective runs: reranker token limit and BM25 stemming", "",
               "Base = 512-token reranker, unstemmed BM25. Paired change in page@5 on the same questions.", "",
               table(["variant", "config", "level", "RAG type", "n", "base page@5", "variant page@5", "delta [95% CI]"],
                     var_rows), ""]

    lat_rows = []
    for config, res in sorted(ret.items()):
        L = res["latency"]
        lat_rows.append([config, L["chunks"]] + [f"{L[k]['p50']:.1f} / {L[k]['p95']:.1f}" if k in L else ""
                                                 for k in ("embed_ms", "dense_ms", "bm25_ms", "rerank50_ms")])
    md += ["### 3.4 Query latency on the slice (p50 / p95 ms, batch 1, whole index)", "",
           table(["config", "chunks", "query embed", "dense top-100", "BM25 top-100", "rerank 50"], lat_rows), ""]

    # ---------------------------------------------------------------- 4. systems scaling
    sp = results / "systems.json"
    if sp.exists():
        s = load(sp)
        md += ["## 4. Index scaling beyond the corpus (synthetic, latency and memory only)", "",
               table(["vectors", "fp16 GiB", "exact GPU p50 ms (batch 1)", "p95", "batch-32 q/s"],
                     [[f"{r['n']:,}", f"{r.get('bytes', 0) / 2**30:.2f}", f"{r['batch1_ms']['p50']:.2f}",
                       f"{r['batch1_ms']['p95']:.2f}", f"{r['batch32_qps']:.0f}"] if r.get("fits") else
                      [f"{r['n']:,}", "does not fit", "", "", ""] for r in s["dense_gpu"]]), ""]
        if s["hnsw_cpu"]:
            md += [table(["vectors", "HNSW build s", "ef32 ms", "ef32 recall@10", "ef128 ms", "ef128 recall@10"],
                         [[f"{r['n']:,}", f"{r['build_s']:.0f}", f"{r['ef32']['ms']['p50']:.2f}",
                           f"{r['ef32']['recall@10']:.3f}", f"{r['ef128']['ms']['p50']:.2f}",
                           f"{r['ef128']['recall@10']:.3f}"] for r in s["hnsw_cpu"]]), ""]
        md += [table(["chunks", "BM25 MiB", "p50 ms", "p95 ms"],
                     [[f"{r['n']:,}", f"{r['bytes'] / 2**20:.0f}", f"{r['ms']['p50']:.1f}", f"{r['ms']['p95']:.1f}"]
                      for r in s["bm25"]]), ""]

    # ---------------------------------------------------------------- 5. generation
    gens = [load(p) for p in sorted((results / "generation").glob("*.json"))]
    if gens:
        rows, scored = [], []
        for g in gens:
            sc = [{"qid": it["qid"], **score_answer(qa[it["qid"]]["answer"], it["answer"])} for it in g["items"]]
            scored.append({"model": g["model"], "setting": g["setting"], "scores": sc})
            num = [s["num_match"] for s in sc if "num_match" in s]
            ntoks = sum(it["new_tokens"] for it in g["items"])
            rows.append([g["model"].split("/")[-1], g["setting"], f"{g['params'] / 1e9:.2f}", len(num),
                         fmt(*ci(num)), fmt(*ci([s["f1"] for s in sc])), f"{100 * np.mean([s['refused'] for s in sc]):.0f}",
                         f"{g['wall_seconds']:.0f}", f"{ntoks / g['wall_seconds']:.0f}", f"{g['peak_vram_gb']:.1f}"])
        (OUT / "generation_scores.json").write_text(json.dumps(scored, indent=1), encoding="utf-8")
        md += ["## 5. End-to-end answers (deterministic scoring)", "",
               "`num match`: on questions whose gold answer contains a number, the answer's opening contains that "
               "number within 2% (a thousand-fold unit shift is accepted). `F1`: token F1 against the gold answer. "
               "These are strict proxies; FinanceBench normally uses an LLM or human judge, so absolute levels are "
               "lower bounds and the comparisons between rows are what to read.", "",
               table(["model", "setting", "params B", "n numeric", "num match %", "token F1 %", "refusals %", "wall s",
                      "gen tok/s", "peak VRAM GB"], rows), ""]

    md += _judge_section(gens and scored)
    md += _metrics_section(results, per)
    (OUT / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    _figures(scaling, levels, gens and scored)
    print(f"wrote {OUT / 'RESULTS.md'}")


def kappa(a: list[str], b: list[str]) -> float:
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def _judge_section(scored) -> list[str]:
    jdir = OUT / "judge"
    if not (jdir / "key.json").exists():
        return []
    key = json.loads((jdir / "key.json").read_text(encoding="utf-8"))
    claude = {}
    for f in sorted((jdir / "claude").glob("*.tsv")):
        for line in f.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and parts[0] in key:
                claude[parts[0]] = parts[1].strip()
    gemini = {}
    if (jdir / "gemini.jsonl").exists():
        for line in open(jdir / "gemini.jsonl", encoding="utf-8"):
            r = json.loads(line)
            gemini[r["id"]] = r["verdict"]
    md = ["## 6. LLM-as-judge (Claude, blind; Gemini check on a stratified sample)", "",
          f"Rubric: `hpc_eval/judge_rubric.md`. Claude judged {len(claude)} of {len(key)} core-grid answers blind "
          f"(shuffled, model and setting hidden). Gemini judged {len(gemini)}. Accuracy = share `correct`; lenient = "
          "correct + 0.5 partial; hallucination = wrong / (answers that did not refuse). Mean % [95% CI].", ""]
    cells = defaultdict(list)
    for iid, v in claude.items():
        k = key[iid]
        cells[(k["model"].split("/")[-1], k["setting"])].append(v)
    rows = []
    for (model, setting), vs in sorted(cells.items()):
        answered = [v for v in vs if v != "refused"]
        rows.append([model, setting, len(vs), fmt(*ci([v == "correct" for v in vs])),
                     fmt(*ci([1.0 if v == "correct" else 0.5 if v == "partial" else 0.0 for v in vs])),
                     f"{100 * np.mean([v == 'refused' for v in vs]):.0f}",
                     f"{100 * np.mean([v == 'wrong' for v in answered]):.0f}" if answered else ""])
    md += [table(["model", "setting", "n", "accuracy", "lenient", "refused %", "hallucination %"], rows), ""]
    both = sorted(set(claude) & set(gemini))
    if both:
        a, b = [claude[i] for i in both], [gemini[i] for i in both]
        agree = np.mean([x == y for x, y in zip(a, b)])
        ab, bb = [x == "correct" for x in a], [y == "correct" for y in b]
        md += [f"Claude vs Gemini on {len(both)} shared items: raw agreement {100 * agree:.1f}%, Cohen's kappa "
               f"{kappa(a, b):.3f} (4 classes), {kappa([str(x) for x in ab], [str(y) for y in bb]):.3f} "
               f"(correct vs not). Accuracy on these items: Claude {100 * np.mean(ab):.1f}%, Gemini "
               f"{100 * np.mean(bb):.1f}%.", ""]
        conf = defaultdict(int)
        for x, y in zip(a, b):
            conf[(x, y)] += 1
        labs = ["correct", "partial", "wrong", "refused"]
        md += ["Confusion (rows Claude, columns Gemini):", "",
               table(["Claude \\ Gemini"] + labs, [[x] + [conf[(x, y)] for y in labs] for x in labs]), ""]
    mpath = OUT / "raw" / "judge_mistral.jsonl"
    if mpath.exists():
        mistral = {}
        for line in open(mpath, encoding="utf-8"):
            r = json.loads(line)
            mistral[r["id"]] = r["verdict"]
        both = sorted(set(claude) & set(mistral))
        a, b = [claude[i] for i in both], [mistral[i] for i in both]
        ab, bb = [x == "correct" for x in a], [y == "correct" for y in b]
        md += [f"Claude vs Mistral-Small-24B (open-weight, 4-bit) on {len(both)} items: raw agreement "
               f"{100 * np.mean([x == y for x, y in zip(a, b)]):.1f}%, kappa {kappa(a, b):.3f} (4 classes), "
               f"{kappa([str(x) for x in ab], [str(y) for y in bb]):.3f} (correct vs not); unparsed "
               f"{sum(v == 'unparsed' for v in b)}.", ""]
        mcells = defaultdict(list)
        for iid, v in mistral.items():
            k = key[iid]
            mcells[(k["model"].split("/")[-1], k["setting"])].append(v)
        md += [table(["model", "setting", "Claude accuracy", "Mistral accuracy"],
                     [[m, s, f"{100 * np.mean([v == 'correct' for v in cells[(m, s)]]):.1f}",
                       f"{100 * np.mean([v == 'correct' for v in vs]):.1f}"]
                      for (m, s), vs in sorted(mcells.items()) if (m, s) in cells]), ""]
        three = sorted(set(claude) & set(mistral) & set(gemini))
        if three:
            md += [f"Three judges on the {len(three)}-item Gemini sample: all agree on "
                   f"{100 * np.mean([claude[i] == mistral[i] == gemini[i] for i in three]):.1f}%; "
                   f"Gemini-Mistral kappa {kappa([gemini[i] for i in three], [mistral[i] for i in three]):.3f}.", ""]
    if scored:
        det = {}
        for s in scored:
            for r in s["scores"]:
                det[(s["model"], s["setting"], r["qid"])] = r
        pairs = [(det[(k["model"], k["setting"], k["qid"])].get("num_match"), claude[i] == "correct")
                 for i, k in key.items() if i in claude and (k["model"], k["setting"], k["qid"]) in det]
        pairs = [(x, y) for x, y in pairs if x is not None]
        if pairs:
            x = np.array([p[0] for p in pairs]); y = np.array([p[1] for p in pairs], dtype=float)
            md += [f"Deterministic `num match` vs Claude `correct` on {len(pairs)} numeric items: agreement "
                   f"{100 * np.mean(x == y):.1f}%; rule-scorer accuracy {100 * x.mean():.1f}% vs judge "
                   f"{100 * y.mean():.1f}%.", ""]
    return md


def _metrics_section(results: Path, per: dict) -> list[str]:
    """Section 7: the ten industry-standard RAG metrics in one place (definitions in eval_results/METRICS.md)."""
    rpath, gpath = results / "metrics_retrieval.json.gz", results / "metrics_generation.json.gz"
    if not rpath.exists() or not gpath.exists():
        return []
    md = ["## 7. Industry-standard RAG metrics (definitions: `eval_results/METRICS.md`)", ""]
    rrows = load(rpath)
    groups = defaultdict(list)
    for r in rrows:
        if r["level"] == "all":
            groups[(r["config"], r["rag_type"])].append(r)
    rows = []
    for (config, rt), rs in sorted(groups.items()):
        base = per.get((config, "all", 0, rt), {})
        rows.append([config, rt,
                     f"{100 * np.mean([v['page@5'] for v in base.values()]):.1f}" if base else "",
                     f"{100 * np.mean([v['rr'] for v in base.values()]):.1f}" if base else "",
                     f"{100 * np.mean([v['ev@5'] for v in base.values() if 'ev@5' in v]):.1f}" if base else "",
                     f"{100 * np.mean([r['context_precision@5'] for r in rs]):.1f}",
                     f"{100 * np.mean([r['ndcg@10'] for r in rs]):.1f}",
                     f"{100 * np.mean([r.get('context_relevance', np.nan) for r in rs]):.1f}"])
    md += ["### 7.1 Retrieval metrics (whole corpus, 150 questions, %)", "",
           table(["config", "RAG type", "hit rate (page@5)", "MRR", "context recall (ev@5)", "context precision@5",
                  "nDCG@10", "context relevance"], rows), ""]

    jdir = OUT / "judge"
    key = json.loads((jdir / "key.json").read_text(encoding="utf-8")) if (jdir / "key.json").exists() else {}
    verdict = {}
    for f in sorted((jdir / "claude").glob("*.tsv")):
        for line in f.read_text(encoding="utf-8").splitlines():
            p = line.split("\t")
            if len(p) >= 2 and p[0] in key:
                k = key[p[0]]
                verdict[(k["model"], k["setting"], k["qid"])] = p[1]
    gcells = defaultdict(list)
    for r in load(gpath):
        gcells[(r["model"], r["setting"])].append(r)

    def m(vals):
        v = [x for x in vals if x is not None]
        return f"{100 * np.mean(v):.1f}" if v else ""

    rows = []
    for (model, setting), rs in sorted(gcells.items()):
        ans = [r for r in rs if not r["refused"]]
        miss = [r for r in rs if not r["context_has_gold"]]
        hit = [r for r in rs if r["context_has_gold"]]
        vs = [verdict.get((model, setting, r["qid"])) for r in rs]
        judged = [v for v in vs if v]
        answered = [v for v in judged if v != "refused"]
        rows.append([model.split("/")[-1], setting, len(ans),
                     m([r["faithfulness"] for r in ans]), m([r["numeric_grounding"] for r in ans]),
                     m([r["answer_relevancy"] for r in ans]), m([r["citation_accuracy"] for r in ans]),
                     m([r["has_citation"] for r in ans]),
                     m([v == "correct" for v in judged]) if judged else "",
                     m([v == "wrong" for v in answered]) if answered else "",
                     m([r["refused"] for r in miss]) if miss else "", m([r["refused"] for r in hit]) if hit else ""])
    md += ["### 7.2 Generation metrics (answered items unless noted, %)", "",
           "faithfulness = answer sentences entailed by the context (DeBERTa-v3-large NLI); numeric grounding = answer "
           "numbers present in the context; answer relevancy = bge-m3 cosine(question, answer) x 100; citation "
           "accuracy = cited passages that are relevant; correctness and hallucination from Claude's blind verdicts "
           "(core settings only); correct abstention = refused when the context lacked the evidence; false refusal = "
           "refused although it was there.", "",
           table(["model", "setting", "answered", "faithfulness", "numeric grounding", "answer relevancy",
                  "citation accuracy", "cites at all", "answer correctness", "hallucination", "correct abstention",
                  "false refusal"], rows), ""]
    return md


def _figures(scaling, levels, scored) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if scaling:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        x = np.arange(len(levels))
        for (config, rag_type), curve in scaling.items():
            if config != "rv_w250" and rag_type != "hybrid_rerank":
                continue
            ys = [np.nan if v is None else v * 100 for v in curve]
            ax.plot(x, ys, marker="o", label=f"{config} / {rag_type}")
        ax.set_xticks(x, levels)
        ax.set_xlabel("documents searched per question")
        ax.set_ylabel("page@5 (%)")
        ax.set_title("Retrieval vs corpus size (FinanceBench, 150 questions)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / "scaling_page5.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=OUT / "raw")
    main(ap.parse_args().results)
