"""Second judge: Gemini scores a stratified sample of the core grid with the same rubric as Claude.

  python judge_gemini.py [--per-cell 20] [--model gemini-2.5-flash] [--rpm 10]

Sample: 20 items from each of the 15 (model, setting) cells = 300 items, seeded. Temperature 0, JSON output.
Throttled to the free-tier rate, resumable (verdicts are appended to eval_results/judge/gemini.jsonl, and items
already judged are skipped). Laptop load is negligible (API calls only). The API key is read from RagEvals/.env
and never printed.
"""
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
JDIR = HERE.parent / "eval_results" / "judge"
VERDICTS = ("correct", "partial", "wrong", "refused")


def api_key() -> str:
    for line in (HERE.parent / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("GOOGLE_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("GOOGLE_API_KEY missing in .env")


def sample(per_cell: int) -> list[dict]:
    key = json.loads((JDIR / "key.json").read_text(encoding="utf-8"))
    items = {}
    for f in sorted((JDIR / "batches").glob("*.jsonl")):
        for line in open(f, encoding="utf-8"):
            it = json.loads(line)
            items[it["id"]] = it
    cells = defaultdict(list)
    for iid, k in sorted(key.items()):
        cells[(k["model"], k["setting"])].append(iid)
    rng = random.Random(1)
    picked = []
    for cell in sorted(cells):
        picked += rng.sample(cells[cell], min(per_cell, len(cells[cell])))
    return [items[i] for i in picked]


def main(per_cell: int, model: str, rpm: int) -> None:
    from google import genai
    from google.genai import types

    rubric = (HERE / "judge_rubric.md").read_text(encoding="utf-8")
    client = genai.Client(api_key=api_key())
    out = JDIR / "gemini.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")}
    todo = [it for it in sample(per_cell) if it["id"] not in done]
    print(f"{len(done)} judged, {len(todo)} to go, ~{len(todo) * 60 / rpm / 60:.0f} min at {rpm} rpm", flush=True)
    schema = {"type": "object", "properties": {"verdict": {"type": "string", "enum": list(VERDICTS)},
                                               "reason": {"type": "string"}}, "required": ["verdict", "reason"]}
    for n, it in enumerate(todo, start=1):
        prompt = (f"{rubric}\n\n---\nQuestion: {it['question']}\nGold answer: {it['gold']}\n"
                  f"Gold justification: {it['justification'] or '(none)'}\nModel answer: {it['answer']}\n")
        for attempt in range(6):
            t0 = time.monotonic()
            try:
                resp = client.models.generate_content(
                    model=model, contents=prompt,
                    config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json",
                                                       response_schema=schema))
                v = json.loads(resp.text)
                break
            except Exception as e:  # rate limit or transient error: back off
                wait = 20 * (attempt + 1)
                print(f"  {it['id']}: {type(e).__name__}, retry in {wait}s", flush=True)
                time.sleep(wait)
        else:
            print(f"  {it['id']}: gave up", flush=True)
            continue
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": it["id"], "verdict": v["verdict"], "reason": v["reason"], "model": model}) + "\n")
        if n % 25 == 0:
            print(f"  {n}/{len(todo)}", flush=True)
        time.sleep(max(0.0, 60 / rpm - (time.monotonic() - t0)))
    print("gemini judging done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=20)
    ap.add_argument("--model", default="gemini-3.5-flash")  # 2.5-flash retired for new keys (2026-11-26)
    ap.add_argument("--rpm", type=int, default=10)
    a = ap.parse_args()
    main(a.per_cell, a.model, a.rpm)
