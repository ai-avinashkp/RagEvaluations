"""Stage 3a: parsing / ingestion quality without a hand-labelled layout set.

1. Per-document ingestion stats for every parser: pages, seconds, elements by type, OCR pages, characters, errors.
2. Page-number convention of FinanceBench evidence (0- or 1-based), decided from the plain PyMuPDF text.
3. Extraction fidelity against FinanceBench's human-selected evidence passages: for each evidence passage and
   parser, the share of its word tokens and of its numbers found on the gold page (page fidelity) and anywhere in
   the document (document fidelity). Numbers matter most: most FinanceBench answers are figures from tables.

Output: results/parse_docs.json, results/parse_quality.json
"""
import re
from collections import Counter

from common import PARSED, RESULTS, load_fb_questions, log, mark_done, read_json, write_json
from models import tokenize

NUM_RE = re.compile(r"^\d[\d,]*(?:\.\d+)?$")
PARSERS = ("pymupdf_plain", "ragevals", "docling")


def norm_tokens(text: str) -> set[str]:
    return {t.replace(",", "") for t in tokenize(text)}


def numbers(tokens: set[str]) -> set[str]:
    return {t for t in tokens if NUM_RE.match(t) and len(t.replace(".", "")) >= 2}  # skip single digits


def recall(needle: set[str], hay: set[str]) -> float | None:
    return len(needle & hay) / len(needle) if needle else None


def main() -> None:
    docs_rows, page_text = [], {}
    for parser in PARSERS:
        for f in sorted((PARSED / parser).glob("*.json.gz")):
            d = read_json(f)
            types = Counter(e["type"] for e in d["elements"])
            docs_rows.append({"parser": parser, "doc_id": d["doc_id"], "category": d["category"],
                              "pages": d["num_pages"], "seconds": d["seconds"], "ocr_pages": d["ocr_pages"],
                              "chars": sum(len(e["text"]) for e in d["elements"]), "types": dict(types),
                              "error": (d["error"] or "").strip().splitlines()[-1:] or None,
                              "peak_vram_gb": d.get("peak_vram_gb")})
            if d["category"] == "financebench":
                pages: dict[int, list[str]] = {}
                for e in d["elements"]:
                    pages.setdefault(e["page"], []).append(e["text"])
                page_text[(parser, d["doc_id"])] = {p: "\n".join(t) for p, t in pages.items()}
    write_json(RESULTS / "parse_docs.json", docs_rows)
    log(f"parse_docs: {len(docs_rows)} rows")

    questions = load_fb_questions()
    votes = Counter()
    for q in questions:
        for ev in q["evidence"]:
            pages = page_text.get(("pymupdf_plain", ev["doc_id"]))
            if not pages:
                continue
            ev_tok = norm_tokens(ev["text"])
            scores = {off: recall(ev_tok, norm_tokens(pages.get(ev["page_raw"] + off, ""))) or 0 for off in (0, 1)}
            if max(scores.values()) > 0.5:
                votes[max(scores, key=scores.get)] += 1
    offset = votes.most_common(1)[0][0] if votes else 1
    log(f"evidence page convention votes {dict(votes)} -> page = page_raw + {offset}")

    rows, doc_cache = [], {}
    for q in questions:
        for k, ev in enumerate(q["evidence"]):
            ev_tok = norm_tokens(ev["text"])
            for parser in PARSERS:
                pages = page_text.get((parser, ev["doc_id"]))
                if pages is None:
                    continue
                page_tok = norm_tokens(pages.get(ev["page_raw"] + offset, ""))
                if (parser, ev["doc_id"]) not in doc_cache:
                    doc_cache[(parser, ev["doc_id"])] = set().union(*(norm_tokens(t) for t in pages.values()))
                doc_tok = doc_cache[(parser, ev["doc_id"])]
                rows.append({"qid": q["qid"], "ev": k, "doc_id": ev["doc_id"], "parser": parser,
                             "page_word_recall": recall(ev_tok, page_tok),
                             "page_num_recall": recall(numbers(ev_tok), page_tok),
                             "doc_word_recall": recall(ev_tok, doc_tok),
                             "doc_num_recall": recall(numbers(ev_tok), doc_tok),
                             "ev_numbers": len(numbers(ev_tok))})
    write_json(RESULTS / "parse_quality.json", {"page_offset": offset, "votes": dict(votes), "rows": rows})
    log(f"parse_quality: {len(rows)} evidence x parser rows")
    mark_done("s3a_parse_eval")


if __name__ == "__main__":
    main()
