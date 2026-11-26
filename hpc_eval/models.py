"""Embedder (bge-m3 dense, CLS pooling), cross-encoder reranker (bge-reranker-v2-m3) and a sparse BM25 index."""
import math
import re
import time
from collections import Counter

import numpy as np
import torch

EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _batches_by_tokens(lengths: list[int], max_tokens: int, max_batch: int):
    """Yield index lists, longest first, so each batch stays under a padded-token budget."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batch, longest = [], 0
    for i in order:
        longest_new = max(longest, lengths[i])
        if batch and (longest_new * (len(batch) + 1) > max_tokens or len(batch) >= max_batch):
            yield batch
            batch, longest_new = [], lengths[i]
        batch.append(i)
        longest = longest_new
    if batch:
        yield batch


class Embedder:
    def __init__(self, max_length: int = 512):
        from transformers import AutoModel, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(EMBED_MODEL)
        self.model = AutoModel.from_pretrained(EMBED_MODEL, dtype=torch.float16).to(DEVICE).eval()
        self.max_length = max_length

    @torch.inference_mode()
    def encode(self, texts: list[str], max_tokens: int = 64_000, max_batch: int = 256) -> tuple[np.ndarray, dict]:
        t0 = time.perf_counter()
        enc = self.tok(texts, truncation=True, max_length=self.max_length, add_special_tokens=True)
        lengths = [len(ids) for ids in enc["input_ids"]]
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float16)
        for idx in _batches_by_tokens(lengths, max_tokens, max_batch):
            feats = self.tok.pad({"input_ids": [enc["input_ids"][i] for i in idx],
                                  "attention_mask": [enc["attention_mask"][i] for i in idx]}, return_tensors="pt")
            feats = {k: v.to(DEVICE) for k, v in feats.items()}
            cls = self.model(**feats).last_hidden_state[:, 0]
            out[idx] = torch.nn.functional.normalize(cls.float(), dim=-1).cpu().numpy().astype(np.float16)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        stats = {"seconds": time.perf_counter() - t0, "n": len(texts), "tokens": int(sum(lengths)),
                 "truncated": int(sum(n >= self.max_length for n in lengths))}
        return out, stats


class Reranker:
    def __init__(self, max_length: int = 512):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(RERANK_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL, dtype=torch.float16)
        self.model = self.model.to(DEVICE).eval()
        self.max_length = max_length

    @torch.inference_mode()
    def score(self, pairs: list[tuple[str, str]], max_tokens: int = 48_000, max_batch: int = 128) -> np.ndarray:
        if not pairs:
            return np.zeros(0, dtype=np.float32)
        enc = self.tok([q for q, _ in pairs], [p for _, p in pairs], truncation="only_second",
                       max_length=self.max_length)
        lengths = [len(ids) for ids in enc["input_ids"]]
        out = np.zeros(len(pairs), dtype=np.float32)
        keys = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc]
        for idx in _batches_by_tokens(lengths, max_tokens, max_batch):
            feats = self.tok.pad({k: [enc[k][i] for i in idx] for k in keys}, return_tensors="pt")
            feats = {k: v.to(DEVICE) for k, v in feats.items()}
            out[idx] = self.model(**feats).logits.view(-1).float().cpu().numpy()
        return out


TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
STOPWORDS = set("""a an and are as at be by for from has have in is it its of on or that the this to was were will
with what which who whom how when where why does did do than then there their they them these those not no
""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


SPLIT_RE = re.compile(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")


def tokenize_stem(text: str) -> list[str]:
    """tokenize() plus letter/digit splitting (fy2018 -> fy 2018) and Snowball (Porter2) stemming."""
    import Stemmer

    stem = _stemmer(Stemmer)
    out = []
    for t in tokenize(text):
        for part in SPLIT_RE.split(t):
            if part and part not in STOPWORDS:
                out.append(part if part[0].isdigit() else stem.stemWord(part))
    return out


def _stemmer(mod, _cache={}):
    if "s" not in _cache:
        _cache["s"] = mod.Stemmer("english")
    return _cache["s"]


class BM25:
    """Okapi BM25 (k1=1.2, b=0.75) as a sparse term-by-chunk matrix; scores every chunk for a query at once."""

    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75, tokenizer=None):
        self.tokenizer = tokenizer or tokenize
        tokenize_ = self.tokenizer
        from scipy import sparse

        t0 = time.perf_counter()
        self.vocab: dict[str, int] = {}
        rows, cols, vals, doc_len = [], [], [], []
        for j, text in enumerate(texts):
            counts = Counter(tokenize_(text))
            doc_len.append(sum(counts.values()))
            for term, c in counts.items():
                rows.append(self.vocab.setdefault(term, len(self.vocab)))
                cols.append(j)
                vals.append(c)
        n = len(texts)
        tf = sparse.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(len(self.vocab), n))
        dl = np.array(doc_len, dtype=np.float32)
        avgdl = float(dl.mean()) if n else 1.0
        df = np.diff(tf.indptr).astype(np.float32)
        idf = np.log1p((n - df + 0.5) / (df + 0.5))
        tf = tf.tocoo()
        norm = tf.data + k1 * (1 - b + b * dl[tf.col] / avgdl)
        w = idf[tf.row] * tf.data * (k1 + 1) / norm
        self.matrix = sparse.csr_matrix((w.astype(np.float32), (tf.row, tf.col)), shape=tf.shape)
        self.build_seconds = time.perf_counter() - t0
        self.n = n

    def scores(self, query: str) -> np.ndarray:
        ids = [self.vocab[t] for t in self.tokenizer(query) if t in self.vocab]
        if not ids:
            return np.zeros(self.n, dtype=np.float32)
        return np.asarray(self.matrix[ids].sum(axis=0)).ravel()

    def nbytes(self) -> int:
        m = self.matrix
        return m.data.nbytes + m.indices.nbytes + m.indptr.nbytes


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    score: dict[int, float] = {}
    for ranking in rankings:
        for r, item in enumerate(ranking):
            score[item] = score.get(item, 0.0) + 1.0 / (k + r + 1)
    return sorted(score, key=lambda i: -score[i])


def free_cuda(*objs) -> None:
    for o in objs:
        del o
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


def gpu_mem_gb() -> float:
    return torch.cuda.max_memory_allocated() / 2**30 if DEVICE == "cuda" else math.nan
