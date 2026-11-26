"""Shared paths, safe-stop handling and small I/O helpers for the HPC evaluation stages.

Every stage writes one output file per unit of work (document, index, config) atomically, and skips units whose
output already exists, so rerunning a stage resumes it. SIGINT (sent by run_job.sh before the walltime) or a STOP
file makes the stage finish the current unit and exit.
"""
import ast
import gzip
import json
import os
import signal
import sys
import time
from pathlib import Path

BASE = Path(os.environ.get("RAG_BASE", f"/Data3/{os.environ.get('USER', 'user')}/rag"))
DATA = BASE / "data"
RAW = DATA / "raw"
OUT = BASE / "out"
PARSED = OUT / "parsed"        # parsed/<parser>/<doc_id>.json.gz
INDEX = OUT / "index"          # index/<config>/...
RESULTS = OUT / "results"
JOB_DIR = Path(os.environ.get("JOB_DIR", f"/Data3/{os.environ.get('USER', 'user')}/hpc/jobs/rag_eval"))

_stop = False


def _on_sigint(signum, frame):
    global _stop
    _stop = True
    log("SIGINT received: finishing the current unit, then exiting")


signal.signal(signal.SIGINT, _on_sigint)


def should_stop() -> bool:
    return _stop or (JOB_DIR / "STOP").exists()


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {msg}", flush=True)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_json(path: Path, obj, gz: bool = False) -> None:
    data = json.dumps(obj, ensure_ascii=False).encode()
    atomic_write_bytes(path, gzip.compress(data) if gz else data)


def read_json(path: Path):
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    return json.loads(data)


def load_manifest() -> list[dict]:
    """All documents: the project manifest (non-FinanceBench rows) plus every FinanceBench filing."""
    import csv

    with open(DATA / "manifest.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["category"] != "financebench"]
    fb_dir = RAW / "financebench_all"
    for pdf in sorted(fb_dir.glob("*.pdf")):
        rows.append({"doc_id": f"fb_{pdf.stem}", "filename": f"financebench_all/{pdf.name}", "type": "pdf",
                     "category": "financebench", "domain": "finance"})
    return rows


def load_fb_questions() -> list[dict]:
    """FinanceBench open-source QA with gold doc ids and evidence (page numbers as given, convention fixed later)."""
    qs = []
    for line in open(DATA / "qa" / "financebench_open_source.jsonl", encoding="utf-8"):
        r = json.loads(line)
        ev = r["evidence"] if isinstance(r["evidence"], list) else ast.literal_eval(r["evidence"])
        qs.append({
            "qid": r["financebench_id"], "question": r["question"], "answer": r["answer"],
            "question_type": r["question_type"], "reasoning": r.get("question_reasoning"),
            "gold_docs": sorted({f"fb_{e['doc_name']}" for e in ev}),
            "evidence": [{"doc_id": f"fb_{e['doc_name']}", "page_raw": int(e["evidence_page_num"]),
                          "text": e["evidence_text"], "full_page": e.get("evidence_text_full_page", "")} for e in ev],
        })
    return qs


def done_marker(name: str) -> Path:
    return OUT / "stages" / f"{name}.done"


def mark_done(name: str, info: dict | None = None) -> None:
    write_json(done_marker(name), {"finished": time.strftime("%Y-%m-%d %H:%M:%S"), **(info or {})})


def exit_if_stopped(stage: str) -> None:
    if should_stop():
        log(f"{stage}: stopped early, rerun resumes")
        sys.exit(3)
