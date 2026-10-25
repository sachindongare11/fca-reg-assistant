"""Postgres access and schema."""

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from fca_rag import settings

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS provisions (
    ref             text PRIMARY KEY,
    sourcebook      text NOT NULL,
    chapter         text NOT NULL,
    section         text NOT NULL,
    number          text NOT NULL,
    type            char(1) NOT NULL,
    chapter_title   text NOT NULL,
    section_title   text NOT NULL,
    text            text NOT NULL,
    cross_refs      text[] NOT NULL DEFAULT '{{}}',
    glossary_ids    text[] NOT NULL DEFAULT '{{}}',
    glossary_terms  text[] NOT NULL DEFAULT '{{}}',
    url             text NOT NULL,
    provision_id    text,
    effective_date  text,
    instruments     text[] NOT NULL DEFAULT '{{}}',
    source          text NOT NULL,
    synthetic       boolean NOT NULL
);
CREATE INDEX IF NOT EXISTS provisions_section_idx ON provisions (sourcebook, section);

CREATE TABLE IF NOT EXISTS chunks (
    id          serial PRIMARY KEY,
    ref         text NOT NULL REFERENCES provisions(ref) ON DELETE CASCADE,
    idx         int NOT NULL,
    content     text NOT NULL,
    embed_text  text NOT NULL,
    embedding   vector({dim}) NOT NULL,
    UNIQUE (ref, idx)
);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS glossary (
    id          text PRIMARY KEY,
    term        text NOT NULL,
    definition  text NOT NULL
);

CREATE TABLE IF NOT EXISTS index_meta (
    key   text PRIMARY KEY,
    value text NOT NULL
);
"""

# Audit trail: one row per answered request. Kept outside SCHEMA so re-indexing
# (create_schema(reset=True)) never drops it.
AUDIT_SCHEMA = """
CREATE TABLE IF NOT EXISTS request_log (
    id                bigserial PRIMARY KEY,
    created_at        timestamptz NOT NULL DEFAULT now(),
    question          text NOT NULL,
    retrieval_mode    text NOT NULL,
    retrieved_refs    text[] NOT NULL,
    context_refs      text[] NOT NULL,
    chunk_ids         int[] NOT NULL,
    models            text[] NOT NULL,
    prompt_versions   jsonb NOT NULL,
    input_tokens      int NOT NULL,
    output_tokens     int NOT NULL,
    cost_usd          numeric(12, 6),
    latency_ms        numeric(12, 1),
    timings_ms        jsonb NOT NULL,
    answer            text NOT NULL,
    refused           boolean NOT NULL,
    refusal_reason    text NOT NULL,
    draft             text NOT NULL,
    sentences         jsonb NOT NULL,
    llm_calls         jsonb NOT NULL,
    index_built_at    text,
    client            text
);
CREATE INDEX IF NOT EXISTS request_log_created_idx ON request_log (created_at DESC);
"""


def connect() -> psycopg.Connection:
    conn = psycopg.connect(settings.database_url(), row_factory=dict_row)
    register_vector(conn)
    return conn


def create_schema(conn: psycopg.Connection, dim: int, reset: bool = False) -> None:
    if reset:
        conn.execute("DROP TABLE IF EXISTS chunks, provisions, glossary, index_meta CASCADE")
    conn.execute(SCHEMA.format(dim=dim))
    conn.execute(AUDIT_SCHEMA)
    conn.commit()


def create_audit_schema(conn: psycopg.Connection) -> None:
    conn.execute(AUDIT_SCHEMA)
    conn.commit()
