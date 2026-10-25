"""Audit trail: write one request_log row per answered question."""

import json
from dataclasses import asdict

import psycopg
from psycopg.types.json import Jsonb

from fca_rag.generate.answer import AnswerResult


def log_row(result: AnswerResult, mode: str, chunk_ids: list[int], index_built_at: str | None = None,
            client: str | None = None) -> dict:
    """Pure function: the values stored for one request."""
    calls = result.llm_calls
    return {
        "question": result.question,
        "retrieval_mode": mode,
        "retrieved_refs": result.retrieved,
        "context_refs": result.context_refs,
        "chunk_ids": chunk_ids,
        "models": list(dict.fromkeys(f"{c['provider']}:{c['model']}" for c in calls)),
        "prompt_versions": result.prompt_versions,
        "input_tokens": sum(c["input_tokens"] for c in calls),
        "output_tokens": sum(c["output_tokens"] for c in calls),
        "cost_usd": result.cost_usd,
        "latency_ms": result.timings_ms.get("total"),
        "timings_ms": result.timings_ms,
        "answer": result.answer,
        "refused": result.refused,
        "refusal_reason": result.refusal_reason,
        "draft": result.draft,
        "sentences": [asdict(s) for s in result.sentences],
        "llm_calls": calls,
        "index_built_at": index_built_at,
        "client": client,
    }


JSON_COLUMNS = ("prompt_versions", "timings_ms", "sentences", "llm_calls")


def write_log(conn: psycopg.Connection, row: dict) -> int:
    cols = list(row)
    values = [Jsonb(json.loads(json.dumps(row[c], default=str))) if c in JSON_COLUMNS else row[c] for c in cols]
    placeholders = ", ".join(["%s"] * len(cols))
    rec = conn.execute(
        f"INSERT INTO request_log ({', '.join(cols)}) VALUES ({placeholders}) RETURNING id", values
    ).fetchone()
    conn.commit()
    return rec["id"]


def chunk_ids_for(conn: psycopg.Connection, refs: list[str]) -> list[int]:
    """IDs of every chunk of the provisions placed in the LLM context (what the model saw)."""
    if not refs:
        return []
    rows = conn.execute("SELECT id FROM chunks WHERE ref = ANY(%s) ORDER BY id", (refs,)).fetchall()
    return [r["id"] for r in rows]


def index_meta(conn: psycopg.Connection) -> dict[str, str]:
    return {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM index_meta").fetchall()}
