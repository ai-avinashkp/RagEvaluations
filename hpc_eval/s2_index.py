"""Stage 2: chunk each parser's output and build the dense (bge-m3) and BM25 indexes for every index config.

Configs (parser x chunking):
  plain_w250   P0 page text, 250-word windows (50 overlap), never crossing a page
  rv_w100/250/500   P1 page text (elements in reading order), windows of 100/250/500 words (chunk-size sweep)
  rv_el        P1 element-aware: each table / figure-context doc is its own chunk; text blocks merged up to 250 words
  dl_w250, dl_el    the same two chunkings on Docling output (FinanceBench docs Docling covered)

Output: index/<config>/chunks.json.gz, dense.npy (float16, L2-normalised), stats.json
BM25 is rebuilt in seconds at retrieval time, so only its build time and size are recorded here.

  python s2_index.py
"""
import time

import numpy as np

from common import INDEX, PARSED, exit_if_stopped, log, mark_done, read_json, write_json
from models import BM25, Embedder, gpu_mem_gb

CONFIGS = {
    "plain_w250": ("pymupdf_plain", "window", 250),
    "rv_w250": ("ragevals", "window", 250),
    "rv_el": ("ragevals", "element", 250),
    "rv_w100": ("ragevals", "window", 100),
    "rv_w500": ("ragevals", "window", 500),
    "dl_w250": ("docling", "window", 250),
    "dl_el": ("docling", "element", 250),
}
KIND = {"table": "table", "figure": "figure", "caption": "figure", "slide_chart": "figure"}


def windows(words: list[str], size: int) -> list[str]:
    step = max(size - size // 5, 1)
    out = [" ".join(words[i:i + size]) for i in range(0, max(len(words) - size // 5, 1), step)]
    return [t for t in out if t]


def chunk_doc(doc: dict, mode: str, size: int) -> list[dict]:
    by_page: dict[int, list[dict]] = {}
    for el in doc["elements"]:
        by_page.setdefault(el["page"], []).append(el)
    chunks = []
    for page in sorted(by_page):
        els = by_page[page]
        if mode == "window":
            for text in windows(" ".join(e["text"] for e in els).split(), size):
                chunks.append({"doc_id": doc["doc_id"], "page": page, "kind": "text", "text": text})
            continue
        buf: list[str] = []

        def flush():
            if buf:
                for text in windows(" ".join(buf).split(), size):
                    chunks.append({"doc_id": doc["doc_id"], "page": page, "kind": "text", "text": text})
                buf.clear()

        for el in els:
            kind = KIND.get(el["type"], "text")
            if kind == "text":
                buf.append(el["text"])
                if sum(len(t.split()) for t in buf) >= size:
                    flush()
            else:
                flush()
                for text in windows(el["text"].split(), 2 * size):  # big tables keep up to 500 words per chunk
                    chunks.append({"doc_id": doc["doc_id"], "page": page, "kind": kind, "text": text})
        flush()
    return chunks


def main() -> None:
    embedder = None
    for name, (parser, mode, size) in CONFIGS.items():
        out_dir = INDEX / name
        if (out_dir / "stats.json").exists():
            continue
        files = sorted((PARSED / parser).glob("*.json.gz"))
        if not files:
            log(f"{name}: no parsed docs for {parser}, skipped")
            continue
        t0 = time.perf_counter()
        chunks, n_docs, n_err = [], 0, 0
        for f in files:
            doc = read_json(f)
            if doc["error"]:
                n_err += 1
                continue
            n_docs += 1
            chunks.extend(chunk_doc(doc, mode, size))
        chunk_s = time.perf_counter() - t0
        if embedder is None:
            embedder = Embedder(max_length=1024)
        log(f"{name}: {n_docs} docs, {len(chunks)} chunks, embedding ...")
        dense, est = embedder.encode([c["text"] for c in chunks])
        bm25 = BM25([c["text"] for c in chunks])
        stats = {
            "config": name, "parser": parser, "mode": mode, "size": size, "docs": n_docs, "parse_errors": n_err,
            "chunks": len(chunks), "chunk_seconds": chunk_s, "embed_seconds": est["seconds"],
            "embed_tokens": est["tokens"], "embed_truncated": est["truncated"],
            "chunks_per_s": len(chunks) / est["seconds"], "tokens_per_s": est["tokens"] / est["seconds"],
            "dense_bytes": int(dense.nbytes), "bm25_build_seconds": bm25.build_seconds, "bm25_bytes": bm25.nbytes(),
            "peak_vram_gb": gpu_mem_gb(),
            "kinds": {k: sum(c["kind"] == k for c in chunks) for k in ("text", "table", "figure")},
        }
        write_json(out_dir / "chunks.json.gz", chunks, gz=True)
        np.save(out_dir / "dense.tmp.npy", dense)
        (out_dir / "dense.tmp.npy").replace(out_dir / "dense.npy")
        write_json(out_dir / "stats.json", stats)
        log(f"{name}: embed {est['seconds']:.0f}s ({stats['chunks_per_s']:.0f} chunks/s), "
            f"bm25 {bm25.build_seconds:.1f}s, peak VRAM {stats['peak_vram_gb']:.1f} GB")
        exit_if_stopped("s2_index")
    mark_done("s2_index")


if __name__ == "__main__":
    main()
