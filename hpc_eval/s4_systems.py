"""Stage 4: systems scaling of the retrieval index beyond the real corpus (synthetic, latency and memory only).

Real chunk embeddings (rv_w250) are tiled with Gaussian jitter to N = 1e4 ... 4e6 vectors, and the real BM25
posting matrix is tiled column-wise to the same N. Quality is NOT measured on these synthetic corpora (only
latency, memory and, for HNSW, recall against exact search on the same vectors).

  exact dense search on the GPU slice (fp16 matmul + top-k), batch 1 and batch 32
  FAISS HNSW (M=32, CPU) build time, latency and recall@10 vs exact, up to 3e5 vectors
  BM25 query latency on the tiled posting matrix

Output: results/systems.json
"""
import time

import numpy as np
import torch

from common import INDEX, RESULTS, exit_if_stopped, load_fb_questions, log, mark_done, read_json, write_json
from models import BM25, DEVICE, Embedder

DENSE_N = (10_000, 30_000, 100_000, 300_000, 1_000_000, 2_000_000, 4_000_000)
HNSW_N = (10_000, 100_000, 300_000)
BM25_N = (10_000, 100_000, 300_000, 1_000_000)


def tiled(base: np.ndarray, n: int, rng: np.random.Generator, block: int = 250_000) -> np.ndarray:
    """n unit vectors: the real ones first, then jittered copies; built block by block (RAM limit 32 GB)."""
    out = np.empty((n, base.shape[1]), dtype=np.float16)
    for start in range(0, n, block):
        stop = min(start + block, n)
        x = base[np.arange(start, stop) % len(base)].astype(np.float32)
        jitter = np.arange(start, stop) >= len(base)
        x[jitter] += rng.normal(0, 0.02, size=(int(jitter.sum()), x.shape[1])).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        out[start:stop] = x
    return out


def pct(v):
    return {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}


def main() -> None:
    rng = np.random.default_rng(0)
    base = np.load(INDEX / "rv_w250" / "dense.npy")
    questions = [q["question"] for q in load_fb_questions()][:100]
    emb = Embedder(max_length=512)
    qv, _ = emb.encode(questions)
    del emb
    torch.cuda.empty_cache()
    out = {"dense_gpu": [], "hnsw_cpu": [], "bm25": [], "base_chunks": len(base)}

    qt = torch.from_numpy(qv).to(DEVICE)
    for n in DENSE_N:
        x = tiled(base, n, rng)
        try:
            xt = torch.from_numpy(x).to(DEVICE)
        except torch.OutOfMemoryError:
            log(f"dense {n}: does not fit on the slice")
            out["dense_gpu"].append({"n": n, "fits": False})
            break
        del x
        lat1 = []
        for i in range(len(qt)):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            torch.topk(qt[i:i + 1] @ xt.T, 100).indices.cpu()
            lat1.append((time.perf_counter() - t0) * 1e3)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for i in range(0, len(qt), 32):
            torch.topk(qt[i:i + 32] @ xt.T, 100).indices.cpu()
        batch_qps = len(qt) / (time.perf_counter() - t0)
        out["dense_gpu"].append({"n": n, "fits": True, "bytes": n * base.shape[1] * 2, "batch1_ms": pct(lat1[5:]),
                                 "batch32_qps": batch_qps})
        log(f"dense {n}: p50 {np.percentile(lat1[5:], 50):.2f} ms, batch32 {batch_qps:.0f} q/s")
        del xt
        torch.cuda.empty_cache()
        exit_if_stopped("s4_systems")

    try:
        import faiss
        faiss.omp_set_num_threads(8)
        qf = qv.astype(np.float32)
        for n in HNSW_N:
            x = tiled(base, n, rng).astype(np.float32)
            index = faiss.IndexHNSWFlat(x.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = 80
            t0 = time.perf_counter(); index.add(x); build = time.perf_counter() - t0
            exact = np.argsort(-(qf @ x.T), axis=1)[:, :10]
            row = {"n": n, "build_s": build}
            for ef in (32, 128):
                index.hnsw.efSearch = ef
                lat = []
                found = []
                for i in range(len(qf)):
                    t0 = time.perf_counter(); _, I = index.search(qf[i:i + 1], 10); lat.append((time.perf_counter() - t0) * 1e3)
                    found.append(len(set(I[0]) & set(exact[i])) / 10)
                row[f"ef{ef}"] = {"ms": pct(lat), "recall@10": float(np.mean(found))}
            out["hnsw_cpu"].append(row)
            log(f"hnsw {n}: build {build:.0f}s, ef128 recall {row['ef128']['recall@10']:.3f}")
            del index, x
            exit_if_stopped("s4_systems")
    except ImportError:
        log("faiss not installed; HNSW part skipped")

    from scipy import sparse
    chunks = read_json(INDEX / "rv_w250" / "chunks.json.gz")
    bm = BM25([c["text"] for c in chunks])
    del chunks
    m0 = bm.matrix
    for n in BM25_N:
        reps = -(-n // m0.shape[1])
        bm.matrix = sparse.hstack([m0] * reps, format="csr")[:, :n]
        bm.n = n
        lat = []
        for q in questions:
            t0 = time.perf_counter(); s = bm.scores(q); np.argpartition(-s, 100)[:100]
            lat.append((time.perf_counter() - t0) * 1e3)
        out["bm25"].append({"n": n, "bytes": bm.nbytes(), "ms": pct(lat)})
        log(f"bm25 {n}: p50 {np.percentile(lat, 50):.1f} ms, {bm.nbytes() / 2**20:.0f} MiB")
    write_json(RESULTS / "systems.json", out)
    mark_done("s4_systems")


if __name__ == "__main__":
    main()
