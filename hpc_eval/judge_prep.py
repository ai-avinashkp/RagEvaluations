"""Prepare blind judging batches for the core grid (5 models x {closed, oracle, rag5} x 150 questions).

  python judge_prep.py [--results ../eval_results/raw] [--batch 50]

Writes eval_results/judge/batches/batch_XXX.jsonl (only id, question, gold, justification, answer; items are
shuffled across models and settings so the judge cannot tell which system wrote an answer) and
eval_results/judge/key.json (id -> model, setting, qid), which the judge does not open while judging.
Claude's verdicts go to eval_results/judge/claude/batch_XXX.tsv (id <TAB> verdict <TAB> reason).
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "eval_results"
CORE = ("closed", "oracle", "rag5")
MAX_ANSWER_CHARS = 800
MAX_JUSTIFICATION_CHARS = 300


def main(results: Path, batch: int) -> None:
    qa = {}
    for line in open(HERE.parent / "data" / "qa" / "financebench_open_source.jsonl", encoding="utf-8"):
        r = json.loads(line)
        qa[r["financebench_id"]] = r
    items, key = [], {}
    for p in sorted((results / "generation").glob("*.json")):
        g = json.loads(p.read_text(encoding="utf-8"))
        if g["setting"] not in CORE:
            continue
        for it in g["items"]:
            iid = hashlib.sha1(f"rag|{g['model']}|{g['setting']}|{it['qid']}".encode()).hexdigest()[:10]
            q = qa[it["qid"]]
            key[iid] = {"model": g["model"], "setting": g["setting"], "qid": it["qid"]}
            items.append({"id": iid, "question": q["question"], "gold": q["answer"],
                          "justification": (q.get("justification") or "")[:MAX_JUSTIFICATION_CHARS],
                          "answer": it["answer"][:MAX_ANSWER_CHARS]})
    random.Random(0).shuffle(items)
    jdir = OUT / "judge"
    (jdir / "batches").mkdir(parents=True, exist_ok=True)
    (jdir / "claude").mkdir(exist_ok=True)
    for b in range(0, len(items), batch):
        with open(jdir / "batches" / f"batch_{b // batch:03d}.jsonl", "w", encoding="utf-8") as f:
            for it in items[b:b + batch]:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    (jdir / "key.json").write_text(json.dumps(key), encoding="utf-8")
    print(f"{len(items)} items in {-(-len(items) // batch)} batches -> {jdir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=OUT / "raw")
    ap.add_argument("--batch", type=int, default=50)
    a = ap.parse_args()
    main(a.results, a.batch)
