"""Stage 7: industry-standard RAG metrics on the existing run (no new generation).

Retrieval side, per index config x RAG type at the whole-corpus level, top-k units from s3 rankings:
  context_precision@5   RAGAS-style rank-weighted precision: mean over relevant positions of precision@k
  ndcg@10               binary page-level gain (first hit per gold page counts), ideal = number of gold pages
  context_relevance     mean bge-reranker-v2-m3 probability (question, chunk) over the top-5 (TruLens-style)
A chunk is relevant if it is on a gold evidence page or holds >= half of the gold evidence's numbers.

Generation side, for every generation run whose context is known (oracle, rag*):
  faithfulness          share of answer sentences entailed (NLI, max over context passages, P(entail) >= 0.5)
  numeric_grounding     share of the answer's numbers (>= 2 digits, citation markers removed) found in the context
  answer_relevancy      bge-m3 cosine(question, answer)
  citation_accuracy     share of [n] citations whose passage n is relevant; has_citation flag
Refused answers are marked and skipped for the answer-level metrics.

Output: results/metrics_retrieval.json.gz, results/metrics_generation.json.gz
"""
import re
import time

import numpy as np
import torch

from common import INDEX, RESULTS, exit_if_stopped, load_fb_questions, log, mark_done, read_json, write_json
from models import DEVICE, Embedder, Reranker, tokenize
from s5_generate import BASE_SETTINGS, EXTRA_SETTINGS

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
CITE_RE = re.compile(r"\[(\d{1,2})\]")
SENT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
REFUSE_RE = re.compile(r"i don't know|i do not know", re.I)


def numbers(text: str) -> set[str]:
    text = CITE_RE.sub(" ", text)
    out = set()
    for m in NUM_RE.findall(text):
        v = m.replace(",", "").rstrip(".")
        if len(v.replace(".", "")) >= 2:
            out.add(v.rstrip("0").rstrip(".") if "." in v else v)
    return out


def relevant(chunk: dict, gold_pages: set, ev_nums: set) -> bool:
    if (chunk["doc_id"], chunk["page"]) in gold_pages:
        return True
    return bool(ev_nums) and len(ev_nums & numbers(chunk["text"])) >= max(1, len(ev_nums) / 2)


class NLI:
    def __init__(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(NLI_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL, dtype=torch.float16)
        self.model = self.model.to(DEVICE).eval()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.entail = labels["entailment"]

    @torch.inference_mode()
    def entail_prob(self, pairs: list[tuple[str, str]], batch: int = 32) -> np.ndarray:
        out = np.zeros(len(pairs), dtype=np.float32)
        for s in range(0, len(pairs), batch):
            p = pairs[s:s + batch]
            enc = self.tok([a for a, _ in p], [b for _, b in p], truncation="only_first", max_length=512,
                           padding=True, return_tensors="pt").to(DEVICE)
            out[s:s + batch] = torch.softmax(self.model(**enc).logits.float(), -1)[:, self.entail].cpu().numpy()
        return out


def main() -> None:
    questions = load_fb_questions()
    offset = read_json(RESULTS / "parse_quality.json")["page_offset"]
    gold = {}
    for q in questions:
        gp = {(e["doc_id"], e["page_raw"] + offset) for e in q["evidence"]}
        ev = set().union(*(numbers(e["text"]) for e in q["evidence"]))
        gold[q["qid"]] = (gp, ev)
    qtext = {q["qid"]: q["question"] for q in questions}

    reranker = Reranker(max_length=512)
    ret_rows = []
    chunk_cache = {}
    for res_path in sorted((RESULTS / "retrieval").glob("*.json.gz")):
        config = res_path.name[:-len(".json.gz")]
        if config == "rv_w100" or not (INDEX / config / "chunks.json.gz").exists():
            continue
        chunks = read_json(INDEX / config / "chunks.json.gz")
        chunk_cache[config] = chunks
        rankings = read_json(res_path)["rankings"]
        keys = [k for k in rankings if k.split("|")[0] in ("all", "cmp") and k.split("|")[2] != "parent_child"]
        pairs, meta = [], []
        for k in keys:
            level, seed, rag_type, qid = k.split("|")
            ids = rankings[k]
            gp, ev = gold[qid]
            rel = [relevant(chunks[j], gp, ev) for j in ids[:10]]
            top5 = rel[:5]
            cp = (sum(sum(top5[:i + 1]) / (i + 1) for i in range(5) if top5[i]) / sum(top5)) if any(top5) else 0.0
            seen, dcg = set(), 0.0
            for r, j in enumerate(ids[:10]):
                key = (chunks[j]["doc_id"], chunks[j]["page"])
                if key in gp and key not in seen:
                    seen.add(key)
                    dcg += 1 / np.log2(r + 2)
            idcg = sum(1 / np.log2(r + 2) for r in range(min(len(gp), 10)))
            ret_rows.append({"config": config, "level": level, "rag_type": rag_type, "qid": qid,
                             "context_precision@5": cp, "ndcg@10": dcg / idcg if idcg else 0.0})
            for j in ids[:5]:
                pairs.append((qtext[qid], chunks[j]["text"]))
                meta.append(len(ret_rows) - 1)
        t0 = time.perf_counter()
        probs = 1 / (1 + np.exp(-reranker.score(pairs)))
        agg = {}
        for m, p in zip(meta, probs):
            agg.setdefault(m, []).append(float(p))
        for m, v in agg.items():
            ret_rows[m]["context_relevance"] = float(np.mean(v))
        log(f"retrieval metrics {config}: {len(keys)} rankings, rerank {time.perf_counter() - t0:.0f}s")
        exit_if_stopped("s7_metrics")
    write_json(RESULTS / "metrics_retrieval.json.gz", ret_rows, gz=True)
    del reranker
    torch.cuda.empty_cache()

    embedder, nli = Embedder(max_length=512), NLI()
    settings = dict(BASE_SETTINGS, **EXTRA_SETTINGS)
    gen_rows, rank_cache = [], {}
    for gpath in sorted((RESULTS / "generation").glob("*.json")):
        g = read_json(gpath)
        setting = g["setting"]
        if setting == "closed":
            continue
        spec = settings[setting]
        contexts = {}
        for q in questions:
            if setting == "oracle":
                contexts[q["qid"]] = [{"doc_id": e["doc_id"], "page": e["page_raw"] + offset,
                                       "text": e["full_page"] or e["text"]} for e in q["evidence"]]
            else:
                config, level, seed, rag_type, k = spec
                if config not in rank_cache:
                    rank_cache[config] = read_json(RESULTS / "retrieval" / f"{config}.json.gz")["rankings"]
                ids = rank_cache[config].get(f"{level}|{seed}|{rag_type}|{q['qid']}", [])[:k]
                contexts[q["qid"]] = [chunk_cache[config][j] for j in ids]
        items = [it for it in g["items"] if not REFUSE_RE.search(it["answer"][:120])]
        pairs, owner = [], []
        sent_count = {}
        for it in items:
            ctx = contexts[it["qid"]]
            sents = [s.strip() for s in SENT_RE.split(CITE_RE.sub("", it["answer"])) if len(s.strip()) > 15][:8]
            sent_count[it["qid"]] = len(sents)
            for si, s in enumerate(sents):
                for c in ctx:
                    pairs.append((c["text"], s))
                    owner.append((it["qid"], si))
        probs = nli.entail_prob(pairs) if pairs else np.zeros(0)
        best = {}
        for (qid, si), p in zip(owner, probs):
            best[(qid, si)] = max(best.get((qid, si), 0.0), float(p))
        qv, _ = embedder.encode([qtext[it["qid"]] for it in items]) if items else (np.zeros((0, 1)), None)
        av, _ = embedder.encode([it["answer"][:2000] for it in items]) if items else (np.zeros((0, 1)), None)
        rel_sim = (qv.astype(np.float32) * av.astype(np.float32)).sum(1) if items else []
        refused = {it["qid"] for it in g["items"]} - {it["qid"] for it in items}
        for idx, it in enumerate(items):
            qid = it["qid"]
            ctx = contexts[qid]
            gp, ev = gold[qid]
            n = sent_count[qid]
            faith = (sum(best.get((qid, i), 0.0) >= 0.5 for i in range(n)) / n) if n else None
            anums = numbers(it["answer"])
            cnums = set().union(*(numbers(c["text"]) for c in ctx)) if ctx else set()
            grounding = (len(anums & cnums) / len(anums)) if anums else None
            cites = [int(c) for c in CITE_RE.findall(it["answer"])]
            valid = [c for c in cites if 1 <= c <= len(ctx)]
            cit_acc = (sum(relevant(ctx[c - 1], gp, ev) for c in valid) / len(valid)) if valid else None
            gen_rows.append({"model": g["model"], "setting": setting, "qid": qid, "refused": False,
                             "faithfulness": faith, "numeric_grounding": grounding,
                             "answer_relevancy": float(rel_sim[idx]), "citation_accuracy": cit_acc,
                             "has_citation": bool(cites),
                             "context_has_gold": any(relevant(c, gp, ev) for c in ctx)})
        for qid in refused:
            gp, ev = gold[qid]
            gen_rows.append({"model": g["model"], "setting": setting, "qid": qid, "refused": True,
                             "context_has_gold": any(relevant(c, gp, ev) for c in contexts[qid])})
        log(f"generation metrics {gpath.stem}: {len(items)} answered, {len(pairs)} NLI pairs")
        exit_if_stopped("s7_metrics")
    write_json(RESULTS / "metrics_generation.json.gz", gen_rows, gz=True)
    mark_done("s7_metrics")


if __name__ == "__main__":
    main()
