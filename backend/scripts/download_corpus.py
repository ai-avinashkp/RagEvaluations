"""Download the public evaluation corpus into data/raw/ and write data/manifest.csv.

Run from backend/:  python -m scripts.download_corpus [--only arxiv,financebench,...]

Idempotent: files already on disk are kept and not re-downloaded.
Your own files go in data/raw/own/ (pdf, pptx, png, jpg) and are picked up automatically.
"""

import argparse
import csv
import json
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import httpx
import pymupdf

from app.config import settings

RAW = settings.raw_dir
QA_DIR = settings.data_dir / "qa"
MAX_BYTES = 60 * 1024 * 1024
MANIFEST_FIELDS = ["doc_id", "filename", "type", "category", "domain", "source_url", "license", "meta"]

ARXIV_CATEGORIES = ["stat.AP", "econ.GN", "q-bio.PE", "physics.ao-ph", "cs.LG", "eess.SY"]
ARXIV_TARGET = 35
ARXIV_MAX_PAGES = 40
FINANCEBENCH_DOCS = 15
WB_REPORTS = 23
WB_SCANNED = 10
WB_SLIDES = 10
WB_MAX_PAGES = 150
OWID_TARGET = 15
OWID_CHARTS = [
    "life-expectancy", "co-emissions-per-capita", "gdp-per-capita-worldbank", "population",
    "share-of-population-in-extreme-poverty", "child-mortality", "annual-co2-emissions-per-country",
    "share-electricity-renewables", "literacy-rate", "children-born-per-woman", "share-of-individuals-using-the-internet",
    "temperature-anomaly", "military-spending-as-a-share-of-gdp-sipri", "per-capita-energy-use",
    "share-of-population-urban", "median-age", "electricity-access", "primary-energy-cons",
]
OWN_EXTENSIONS = {".pdf": "pdf", ".pptx": "pptx", ".png": "image", ".jpg": "image", ".jpeg": "image"}

client = httpx.Client(timeout=120, follow_redirects=True, headers={"User-Agent": "RagEvals research corpus builder"})


def get(url: str, params: dict | None = None, retries: int = 4) -> httpx.Response:
    for attempt in range(retries):
        try:
            r = client.get(url, params=params)
            if r.status_code in (429, 503):
                wait = 10 * (attempt + 1)
                print(f"  {r.status_code} from {url[:60]}, waiting {wait}s")
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r
        except httpx.TransportError as exc:
            print(f"  network error {type(exc).__name__}, retrying")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"giving up on {url}")


def download(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with client.stream("GET", url) as r:
            if r.status_code != 200:
                print(f"  skip {url[:80]} (HTTP {r.status_code})")
                return False
            size = 0
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes():
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise ValueError("file too large")
                    f.write(chunk)
        return True
    except Exception as exc:
        print(f"  skip {url[:80]} ({exc})")
        dest.unlink(missing_ok=True)
        return False


def pdf_pages_ok(path: Path, max_pages: int) -> bool:
    try:
        with pymupdf.open(path) as doc:
            n = doc.page_count
    except Exception:
        n = 0
    if 0 < n <= max_pages:
        return True
    print(f"  drop {path.name} ({n} pages)")
    path.unlink(missing_ok=True)
    return False


def row(doc_id, filename, type_, category, domain, url, license_, meta=None) -> dict:
    return {
        "doc_id": doc_id, "filename": filename, "type": type_, "category": category, "domain": domain,
        "source_url": url, "license": license_, "meta": json.dumps(meta or {}),
    }


def fetch_arxiv() -> list[dict]:
    rows: list[dict] = []
    per_cat = -(-ARXIV_TARGET // len(ARXIV_CATEGORIES))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    for cat in ARXIV_CATEGORIES:
        r = get("https://export.arxiv.org/api/query", {
            "search_query": f"cat:{cat}", "sortBy": "submittedDate", "sortOrder": "descending", "max_results": per_cat * 3,
        })
        time.sleep(3)  # arXiv API etiquette
        got = 0
        for entry in ET.fromstring(r.text).findall("a:entry", ns):
            if got >= per_cat or len(rows) >= ARXIV_TARGET:
                break
            arxiv_id = entry.find("a:id", ns).text.rsplit("/abs/", 1)[-1]
            key = arxiv_id.replace("/", "_")
            dest = RAW / "arxiv" / f"{key}.pdf"
            if not download(f"https://arxiv.org/pdf/{arxiv_id}", dest):
                continue
            time.sleep(3)
            if not pdf_pages_ok(dest, ARXIV_MAX_PAGES):
                continue
            title = " ".join(entry.find("a:title", ns).text.split())
            rows.append(row(f"arxiv_{key}", f"arxiv/{key}.pdf", "pdf", "arxiv", cat,
                            f"https://arxiv.org/abs/{arxiv_id}", "arXiv (per-paper license)", {"title": title}))
            got += 1
        print(f"arxiv {cat}: {got}")
    return rows


def fetch_financebench() -> list[dict]:
    base = "https://raw.githubusercontent.com/patronus-ai/financebench/main/data"
    qa_text = get(f"{base}/financebench_open_source.jsonl").text
    QA_DIR.mkdir(parents=True, exist_ok=True)
    (QA_DIR / "financebench_open_source.jsonl").write_text(qa_text, encoding="utf-8")
    info = {d["doc_name"]: d for d in map(json.loads, get(f"{base}/financebench_document_information.jsonl").text.splitlines())}
    counts = Counter(json.loads(line)["doc_name"] for line in qa_text.splitlines())
    rows = []
    for doc_name, n_questions in counts.most_common(FINANCEBENCH_DOCS):
        dest = RAW / "financebench" / f"{doc_name}.pdf"
        if download(f"https://github.com/patronus-ai/financebench/raw/main/pdfs/{doc_name}.pdf", dest):
            meta = {"doc_name": doc_name, "company": info.get(doc_name, {}).get("company"), "gold_questions": n_questions}
            rows.append(row(f"fb_{doc_name}", f"financebench/{doc_name}.pdf", "pdf", "financebench",
                            info.get(doc_name, {}).get("gics_sector", "finance"), info.get(doc_name, {}).get("doc_link"),
                            "FinanceBench (CC BY-NC 4.0)", meta))
    print(f"financebench: {len(rows)}")
    return rows


def fetch_worldbank(category: str, target: int, params: dict) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    while len(rows) < target and offset < 300:
        r = get("https://search.worldbank.org/api/v3/wds", {
            "format": "json", "rows": 20, "os": offset, "lang_exact": "English",
            "fl": "pdfurl,display_title,docty,docdt,count", **params,
        })
        docs = {k: v for k, v in r.json().get("documents", {}).items() if k != "facets"}
        if not docs:
            break
        offset += 20
        for key, d in docs.items():
            if len(rows) >= target:
                break
            url = (d.get("pdfurl") or "").replace("http://", "https://", 1)
            if not url:
                continue
            dest = RAW / category / f"{key}.pdf"
            if not download(url, dest) or not pdf_pages_ok(dest, WB_MAX_PAGES):
                continue
            meta = {"title": d.get("display_title"), "docty": d.get("docty"), "date": d.get("docdt")}
            rows.append(row(f"{category}_{key}", f"{category}/{key}.pdf", "pdf", category, "development economics",
                            url, "World Bank (mostly CC BY 3.0 IGO)", meta))
    print(f"{category}: {len(rows)}" + ("" if len(rows) >= target else f"  (target {target}, API ran out of matches)"))
    return rows


def fetch_owid() -> list[dict]:
    rows = []
    for slug in OWID_CHARTS:
        if len(rows) >= OWID_TARGET:
            break
        png = RAW / "owid" / f"{slug}.png"
        csv_path = RAW / "owid" / f"{slug}.csv"
        if not download(f"https://ourworldindata.org/grapher/{slug}.png", png):
            continue
        has_csv = download(f"https://ourworldindata.org/grapher/{slug}.csv?v=1&csvType=full&useColumnShortNames=true", csv_path)
        meta = {"chart": slug, "data_csv": f"owid/{slug}.csv" if has_csv else None}
        rows.append(row(f"owid_{slug}", f"owid/{slug}.png", "image", "owid", "global statistics",
                        f"https://ourworldindata.org/grapher/{slug}", "CC BY 4.0", meta))
    print(f"owid: {len(rows)}")
    return rows


def scan_own() -> list[dict]:
    own = RAW / "own"
    own.mkdir(parents=True, exist_ok=True)
    rows = [
        row(f"own_{p.stem}", f"own/{p.name}", OWN_EXTENSIONS[p.suffix.lower()], "own", None, None, "private")
        for p in sorted(own.iterdir()) if p.suffix.lower() in OWN_EXTENSIONS
    ]
    print(f"own: {len(rows)}")
    return rows


SOURCES = {
    "arxiv": fetch_arxiv,
    "financebench": fetch_financebench,
    "worldbank": lambda: fetch_worldbank("worldbank", WB_REPORTS, {"qterm": "economic update", "strdate": "2016-01-01"}),
    "wb_scanned": lambda: fetch_worldbank("wb_scanned", WB_SCANNED, {"qterm": "economic report", "enddate": "1994-12-31"}),
    "wb_slides": lambda: fetch_worldbank("wb_slides", WB_SLIDES, {"qterm": "presentation", "docty_exact": "Presentation"}),
    "owid": fetch_owid,
    "own": scan_own,
}


def read_manifest() -> dict[str, dict]:
    if not settings.manifest_path.exists():
        return {}
    with open(settings.manifest_path, newline="", encoding="utf-8") as f:
        return {r["doc_id"]: r for r in csv.DictReader(f)}


def write_manifest(rows: dict[str, dict]) -> None:
    settings.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(settings.manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(sorted(rows.values(), key=lambda r: r["doc_id"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="comma-separated subset of: " + ",".join(SOURCES))
    args = parser.parse_args()
    names = args.only.split(",") if args.only else list(SOURCES)

    manifest = read_manifest()
    for name in names:
        print(f"== {name}")
        try:
            new_rows = SOURCES[name]()
        except Exception as exc:
            print(f"  {name} failed: {exc}")
            continue
        manifest.update({r["doc_id"]: r for r in new_rows})
        write_manifest(manifest)  # save after each source so progress survives interruptions

    manifest = {k: r for k, r in manifest.items() if (RAW / r["filename"]).exists()}
    write_manifest(manifest)
    print(f"\nmanifest: {len(manifest)} documents -> {settings.manifest_path}")
    print(dict(Counter(r["category"] for r in manifest.values())))


if __name__ == "__main__":
    main()
