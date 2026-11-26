"""Stage 5: end-to-end answers on the 150 FinanceBench questions: generator-size scaling and context settings.

Models (bf16, greedy, thinking off): Qwen3-0.6B, 1.7B, 4B, 8B (one family, size ladder) and Qwen3-4B-Instruct-2507
(the project's default generator).
Settings for every model:
  closed     no context (what the model knows by itself)
  oracle     FinanceBench's gold evidence page(s): the upper bound for retrieval
  rag5       top-5 chunks of rv_w250 / hybrid_rerank on the whole corpus
Extra settings for the default generator: rag1, rag3, rag10 (context size), rag5_n1 / rag5_n16 (corpus size),
rag5_dense (naive RAG), rag5_el (element-aware + rerank).
Scoring happens on the laptop (report.py); this stage only produces answers, token counts and latencies.

Output: results/generation/<model>__<setting>.json
"""
import os
import re
import shutil
import time
from pathlib import Path

import torch

from common import INDEX, RESULTS, exit_if_stopped, load_fb_questions, log, mark_done, read_json, should_stop, write_json

MODELS = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"]
DEFAULT = "Qwen/Qwen3-4B-Instruct-2507"
BASE_SETTINGS = {"closed": None, "oracle": None, "rag5": ("rv_w250", "all", 0, "hybrid_rerank", 5)}
EXTRA_SETTINGS = {
    "rag1": ("rv_w250", "all", 0, "hybrid_rerank", 1),
    "rag3": ("rv_w250", "all", 0, "hybrid_rerank", 3),
    "rag10": ("rv_w250", "all", 0, "hybrid_rerank", 10),
    "rag5_n1": ("rv_w250", "n1", 0, "hybrid_rerank", 5),
    "rag5_n16": ("rv_w250", "n16", 0, "hybrid_rerank", 5),
    "rag5_dense": ("rv_w250", "all", 0, "dense", 5),
    "rag5_el": ("rv_el", "all", 0, "element_aware_rerank", 5),
}
SYSTEM_RAG = ("You are a financial analyst. Answer the question using only the numbered context passages. "
              "Start with the final answer (a number with its unit when the answer is numeric), then give at most "
              "two short sentences of justification citing passage numbers like [2]. If the context does not "
              "contain the answer, reply exactly: I don't know.")
SYSTEM_CLOSED = ("You are a financial analyst. Answer the question from your own knowledge. Start with the final "
                 "answer (a number with its unit when the answer is numeric), then at most two short sentences. "
                 "If you do not know, reply exactly: I don't know.")
MAX_NEW = 320
THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def contexts(questions, setting) -> list[list[str] | None]:
    if setting is None:
        return [None] * len(questions)
    config, level, seed, rag_type, k = setting
    res = read_json(RESULTS / "retrieval" / f"{config}.json.gz")
    chunks = read_json(INDEX / config / "chunks.json.gz")
    out = []
    for q in questions:
        ids = res["rankings"].get(f"{level}|{seed}|{rag_type}|{q['qid']}", [])[:k]
        out.append([f"(source: {chunks[j]['doc_id'][3:]}, page {chunks[j]['page']})\n{chunks[j]['text']}" for j in ids])
    return out


def build_prompt(tok, q: dict, ctx: list[str] | None, closed: bool) -> str:
    if closed:
        msgs = [{"role": "system", "content": SYSTEM_CLOSED}, {"role": "user", "content": q["question"]}]
    else:
        body = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(ctx or []))
        msgs = [{"role": "system", "content": SYSTEM_RAG},
                {"role": "user", "content": f"Context:\n{body}\n\nQuestion: {q['question']}"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


@torch.inference_mode()
def generate_all(model, tok, prompts: list[str], batch: int) -> tuple[list[str], list[dict]]:
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    answers, info = [None] * len(prompts), [None] * len(prompts)
    pos, oom_waits = 0, 0
    while pos < len(order):
        idx = order[pos:pos + batch]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        try:
            torch.cuda.synchronize(); t0 = time.perf_counter()
            gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
        except (torch.OutOfMemoryError, RuntimeError) as e:
            # cuDNN attention reports a failed workspace allocation as a RuntimeError (mha_graph), 2026-11-25 21:21
            if not isinstance(e, torch.OutOfMemoryError) and "mha_graph" not in str(e) and "CUDNN" not in str(e).upper():
                raise
            torch.cuda.empty_cache()
            if batch == 1:
                # PBS does not isolate MIG slices: another user's process can land on ours (2026-11-25 20:40).
                # Wait for memory to free instead of crashing; give up after 1 h.
                oom_waits += 1
                if oom_waits > 12 or should_stop():
                    raise
                log(f"    OOM at batch 1 (slice shared?): waiting 5 min, try {oom_waits}/12")
                time.sleep(300)
                continue
            batch = max(1, batch // 2)
            log(f"    OOM, batch -> {batch}")
            continue
        new = gen[:, enc["input_ids"].shape[1]:]
        for row, i in enumerate(idx):
            n_new = int((new[row] != tok.pad_token_id).sum())
            text = THINK_RE.sub("", tok.decode(new[row], skip_special_tokens=True)).strip()
            answers[i] = text
            info[i] = {"prompt_tokens": int(enc["attention_mask"][row].sum()), "new_tokens": n_new,
                       "batch_seconds": dt, "batch_size": len(idx)}
        pos += len(idx)
    return answers, info


def main() -> None:
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.enable_cudnn_sdp(False)  # use flash / memory-efficient SDPA kernels instead
    questions = load_fb_questions()
    oracle_ctx = [[f"(source: {e['doc_id'][3:]}, gold evidence page)\n{e['full_page'] or e['text']}"
                  for e in q["evidence"]] for q in questions]
    out_dir = RESULTS / "generation"
    for name in MODELS:
        settings = dict(BASE_SETTINGS, **(EXTRA_SETTINGS if name == DEFAULT else {}))
        short = name.split("/")[-1]
        todo = {s: v for s, v in settings.items() if not (out_dir / f"{short}__{s}.json").exists()}
        if not todo:
            continue
        local = snapshot_download(name)
        tok = AutoTokenizer.from_pretrained(local, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        t0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(local, dtype=torch.bfloat16).to("cuda").eval()
        load_s = time.perf_counter() - t0
        n_params = sum(p.numel() for p in model.parameters())
        batch = 32 if n_params < 2e9 else 8 if n_params < 5e9 else 4
        for setting, spec in todo.items():
            ctx = oracle_ctx if setting == "oracle" else contexts(questions, spec)
            prompts = [build_prompt(tok, q, c, setting == "closed") for q, c in zip(questions, ctx)]
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            answers, info = generate_all(model, tok, prompts, batch)
            wall = time.perf_counter() - t0
            write_json(out_dir / f"{short}__{setting}.json", {
                "model": name, "setting": setting, "spec": spec, "params": n_params, "load_seconds": load_s,
                "wall_seconds": wall, "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
                "items": [{"qid": q["qid"], "answer": a, **i} for q, a, i in zip(questions, answers, info)]})
            log(f"  {short} {setting}: {wall:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
            exit_if_stopped("s5_generate")
        del model
        torch.cuda.empty_cache()
        # free disk on the shared, nearly full /Data3: weights are re-downloadable
        if os.environ.get("RAG_DELETE_GENERATORS") == "1":
            repo_dir = Path(local).parents[1]
            shutil.rmtree(repo_dir, ignore_errors=True)
            log(f"  deleted cached weights {repo_dir}")
    mark_done("s5_generate")


if __name__ == "__main__":
    main()
