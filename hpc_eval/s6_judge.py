"""Stage 6: open-weight second judge over all core-grid answers (same blind items and rubric as Claude's judging).

Model: Mistral-Small-24B-Instruct-2501 (Apache-2.0), 4-bit bitsandbytes (pre-quantised copy), greedy, one-word
verdict. A different model family from the judged Qwen models. Items come from judge_items.jsonl (the blind batches
concatenated: id, question, gold, justification, answer); model and setting stay hidden from the judge.
Resumable: verdicts are appended to results/judge_mistral.jsonl and finished ids are skipped.

  python s6_judge.py [--batch 16]
"""
import argparse
import json
import re
import time

import torch

from common import DATA, RESULTS, exit_if_stopped, log, mark_done

MODEL = "unsloth/Mistral-Small-24B-Instruct-2501-bnb-4bit"
LABELS = ("correct", "partial", "wrong", "refused")
LABEL_RE = re.compile(r"\b(correct|partial|wrong|refused)\b", re.I)


def build_prompt(tok, rubric: str, it: dict) -> str:
    user = (f"Question: {it['question']}\nGold answer: {it['gold']}\n"
            f"Gold justification: {it['justification'] or '(none)'}\nModel answer: {it['answer']}\n\n"
            "Reply with exactly one word: correct, partial, wrong, or refused.")
    msgs = [{"role": "system", "content": rubric}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main(batch: int) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rubric = (DATA / "judge_rubric.md").read_text(encoding="utf-8")
    items = [json.loads(l) for l in open(DATA / "judge_items.jsonl", encoding="utf-8")]
    out = RESULTS / "judge_mistral.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")}
    todo = [it for it in items if it["id"] not in done]
    log(f"judge: {len(items)} items, {len(todo)} to judge")
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map="cuda", dtype=torch.bfloat16).eval()
    log(f"model loaded in {time.perf_counter() - t0:.0f}s, {torch.cuda.memory_allocated() / 2**30:.1f} GB")
    prompts = {it["id"]: build_prompt(tok, rubric, it) for it in todo}
    order = sorted(todo, key=lambda it: len(prompts[it["id"]]))
    pos, t_start = 0, time.perf_counter()
    while pos < len(order):
        chunk = order[pos:pos + batch]
        enc = tok([prompts[it["id"]] for it in chunk], return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        try:
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch == 1:
                raise
            batch = max(1, batch // 2)
            log(f"OOM, batch -> {batch}")
            continue
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        with open(out, "a", encoding="utf-8") as f:
            for it, raw in zip(chunk, texts):
                m = LABEL_RE.search(raw)
                f.write(json.dumps({"id": it["id"], "verdict": m.group(1).lower() if m else "unparsed",
                                    "raw": raw.strip(), "model": MODEL}) + "\n")
        pos += len(chunk)
        if (pos // len(chunk)) % 10 == 0:
            rate = pos / (time.perf_counter() - t_start)
            log(f"  {pos}/{len(order)} ({rate:.1f} items/s)")
        exit_if_stopped("s6_judge")
    mark_done("s6_judge", {"items": len(items)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    main(ap.parse_args().batch)
