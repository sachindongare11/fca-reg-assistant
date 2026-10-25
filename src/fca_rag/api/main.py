"""FastAPI backend: uvicorn fca_rag.api.main:app

  POST /ask               answer a question (every request is written to request_log)
  GET  /provisions/{ref}  one provision
  GET  /logs              recent audit-log rows
  GET  /health            index and model status
"""

import threading
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from fca_rag.audit import chunk_ids_for, index_meta, log_row, write_log
from fca_rag.config import HANDBOOK_HOME_URL, PROVISION_TYPES
from fca_rag.db import connect, create_audit_schema
from fca_rag.generate.answer import Answerer

Mode = Literal["vector", "bm25", "hybrid", "hybrid_rerank"]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    mode: Mode = "hybrid_rerank"


class Source(BaseModel):
    ref: str
    type: str
    type_label: str
    via: str  # search | direct | section | xref:<ref>
    chapter_title: str
    section_title: str
    text: str
    link: str  # Handbook home page (T&Cs clause 40); look up `ref` there


class CheckedSentence(BaseModel):
    text: str
    status: str
    verdict: str
    reason: str
    citations: list[str]


class AskResponse(BaseModel):
    log_id: int | None
    question: str
    answer: str
    refused: bool
    refusal_reason: str
    sources: list[Source]
    flagged: list[CheckedSentence]  # stripped from the answer
    partial: list[CheckedSentence]  # kept, but only partly supported
    models: list[str]
    prompt_versions: dict[str, str]
    cost_usd: float | None
    latency_ms: float | None
    timings_ms: dict[str, float]


def create_app(answerer: Answerer | None = None, db=connect) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["answerer"] = answerer or Answerer()
        if answerer is None:
            state["answerer"].retriever.warmup()
        with db() as conn:
            create_audit_schema(conn)
        yield

    app = FastAPI(title="FCA Handbook Q&A", version="0.1.0", lifespan=lifespan)
    retrieval_lock = threading.Lock()  # the retriever shares one DB connection and in-memory models

    @app.get("/health")
    def health():
        with db() as conn:
            n = conn.execute("SELECT count(*) AS n FROM provisions").fetchone()["n"]
            meta = index_meta(conn)
        a: Answerer = state["answerer"]
        return {"status": "ok" if n else "empty_index", "provisions": n, "index": meta,
                "answer_model": f"{a.llm.provider}:{a.llm.model}",
                "judge_model": f"{a.judge.provider}:{a.judge.model}" if a.judge else None}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest, request: Request):
        a: Answerer = state["answerer"]
        with retrieval_lock:
            retrieval = a.retrieve(req.question, req.mode)
        result = a.answer(req.question, mode=req.mode, retrieval=retrieval)

        log_id = None
        with db() as conn:
            row = log_row(result, req.mode, chunk_ids_for(conn, result.context_refs),
                          index_meta(conn).get("built_at"), request.client.host if request.client else None)
            log_id = write_log(conn, row)

        def checked(s):
            return CheckedSentence(text=s.text, status=s.status, verdict=s.verdict, reason=s.reason, citations=s.citations)

        return AskResponse(
            log_id=log_id, question=result.question, answer=result.answer, refused=result.refused,
            refusal_reason=result.refusal_reason,
            sources=[Source(ref=s["ref"], type=s["type"], type_label=PROVISION_TYPES.get(s["type"], s["type"]),
                            via=s["via"], chapter_title=s["chapter_title"], section_title=s["section_title"],
                            text=s["text"], link=HANDBOOK_HOME_URL) for s in result.sources],
            flagged=[checked(s) for s in result.flagged],
            partial=[checked(s) for s in result.sentences if s.verdict == "partial"],
            models=row["models"], prompt_versions=result.prompt_versions, cost_usd=result.cost_usd,
            latency_ms=result.timings_ms.get("total"), timings_ms=result.timings_ms,
        )

    @app.get("/provisions/{ref}")
    def provision(ref: str):
        with db() as conn:
            row = conn.execute(
                "SELECT ref, type, chapter_title, section_title, text, cross_refs, effective_date FROM provisions "
                "WHERE upper(ref) = upper(%s)", (ref,)).fetchone()
        if not row:
            raise HTTPException(404, f"{ref} not found in the loaded sourcebooks")
        return {**row, "type_label": PROVISION_TYPES.get(row["type"], row["type"]), "link": HANDBOOK_HOME_URL}

    @app.get("/logs")
    def logs(limit: int = 20):
        with db() as conn:
            rows = conn.execute(
                "SELECT id, created_at, question, retrieval_mode, retrieved_refs, models, prompt_versions, "
                "input_tokens, output_tokens, cost_usd, latency_ms, refused, refusal_reason, answer "
                "FROM request_log ORDER BY id DESC LIMIT %s", (min(limit, 200),)).fetchall()
        return rows

    return app


app = create_app()
