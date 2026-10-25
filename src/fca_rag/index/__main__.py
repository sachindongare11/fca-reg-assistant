"""Build the search index: python -m fca_rag.index [--reset]

Loads data/processed/provisions.jsonl (+ glossary.jsonl) into Postgres, chunks provisions,
and stores chunk embeddings in pgvector. BM25 is built in memory at query time.
"""

import argparse
import json
import time
from datetime import datetime, timezone

from fca_rag import settings
from fca_rag.config import PROCESSED_DIR
from fca_rag.db import connect, create_schema
from fca_rag.index.chunking import chunk_provision
from fca_rag.ingest import load_provisions
from fca_rag.retrieval.models import embed_passages, embedding_dim


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reset", action="store_true", help="drop and recreate tables")
    args = ap.parse_args()

    t0 = time.time()
    provisions = load_provisions()
    chunks = [c for p in provisions for c in chunk_provision(p)]
    print(f"provisions: {len(provisions)}  chunks: {len(chunks)}  (model {settings.embed_model()})")

    with connect() as conn:
        dim = embedding_dim()
        meta = None
        try:
            meta = conn.execute("SELECT value FROM index_meta WHERE key = 'embed_model'").fetchone()
        except Exception:
            conn.rollback()
        reset = args.reset or (meta is not None and meta["value"] != settings.embed_model())
        create_schema(conn, dim, reset=reset)
        conn.execute("TRUNCATE chunks, provisions, glossary")

        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO provisions (ref, sourcebook, chapter, section, number, type, chapter_title,
                       section_title, text, cross_refs, glossary_ids, glossary_terms, url, provision_id,
                       effective_date, instruments, source, synthetic)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                [
                    (p.ref, p.sourcebook, p.chapter, p.section, p.number, p.type, p.chapter_title,
                     p.section_title, p.text, p.cross_refs, p.glossary_ids, p.glossary_terms,
                     p.source_url, p.provision_id, p.effective_date, p.instruments, p.source, p.synthetic)
                    for p in provisions
                ],
            )
            vectors = embed_passages([c.embed_text for c in chunks])
            cur.executemany(
                "INSERT INTO chunks (ref, idx, content, embed_text, embedding) VALUES (%s,%s,%s,%s,%s)",
                [(c.ref, c.idx, c.content, c.embed_text, v) for c, v in zip(chunks, vectors)],
            )
            glossary_path = PROCESSED_DIR / "glossary.jsonl"
            if glossary_path.exists():
                rows = [json.loads(line) for line in glossary_path.open(encoding="utf-8")]
                cur.executemany(
                    "INSERT INTO glossary (id, term, definition) VALUES (%s,%s,%s) ON CONFLICT (id) DO NOTHING",
                    [(g["id"], g["term"], g["definition"]) for g in rows],
                )
            # built_at ties logged chunk ids to this build (ids change on re-index).
            for key, value in (("embed_model", settings.embed_model()),
                               ("built_at", datetime.now(timezone.utc).isoformat(timespec="seconds")),
                               ("source", provisions[0].source if provisions else "")):
                cur.execute(
                    "INSERT INTO index_meta (key, value) VALUES (%s, %s) "
                    "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                    (key, value),
                )
        conn.commit()
        n = conn.execute("SELECT count(*) AS n FROM chunks").fetchone()["n"]
        g = conn.execute("SELECT count(*) AS n FROM glossary").fetchone()["n"]
    print(f"indexed {n} chunks, {g} glossary entries in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
