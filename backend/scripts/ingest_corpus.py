"""Parse every document in data/manifest.csv and store elements in Postgres.

Run from backend/:  python -m scripts.ingest_corpus [--force] [--workers 4] [--only doc_id1,doc_id2]
Already-parsed documents are skipped unless --force is given.
"""

import argparse
import asyncio
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

from sqlalchemy import select

from app.db import SessionLocal, create_tables, engine
from app.ingest.pipeline import parse_file, read_manifest, store_parsed
from app.models import Document


def _parse(row: dict):
    start = time.perf_counter()
    try:
        return parse_file(row["filename"], row["type"], row["doc_id"]), None, time.perf_counter() - start
    except Exception:
        return None, traceback.format_exc(limit=3), time.perf_counter() - start


async def main(force: bool, workers: int, only: set[str] | None) -> None:
    await create_tables()
    rows = [r for r in read_manifest() if not only or r["doc_id"] in only]
    async with SessionLocal() as session:
        done = set((await session.execute(select(Document.doc_key).where(Document.status == "parsed"))).scalars())
    todo = [r for r in rows if force or r["doc_id"] not in done]
    print(f"{len(rows)} in manifest, {len(todo)} to parse with {workers} workers")

    loop = asyncio.get_running_loop()
    with ProcessPoolExecutor(max_workers=workers) as pool:

        async def run(row):
            return row, await loop.run_in_executor(pool, _parse, row)

        for i, task in enumerate(asyncio.as_completed([run(r) for r in todo]), start=1):
            row, (parsed, error, seconds) = await task
            async with SessionLocal() as session:
                doc = await store_parsed(session, row, parsed, error)
            if error:
                print(f"[{i}/{len(todo)}] ERROR {row['doc_id']}: {error.strip().splitlines()[-1]}")
            else:
                types = {}
                for e in parsed.elements:
                    types[e.element_type] = types.get(e.element_type, 0) + 1
                print(f"[{i}/{len(todo)}] {row['doc_id']}: {doc.num_pages}p {types} ocr={parsed.ocr_pages} {seconds:.1f}s")
    await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only")
    args = parser.parse_args()
    asyncio.run(main(args.force, args.workers, set(args.only.split(",")) if args.only else None))
