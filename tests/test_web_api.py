"""FastAPI app and audit logging, with a fake answerer and an in-memory fake DB."""

import json

from fastapi.testclient import TestClient

from fca_rag.api.main import create_app
from fca_rag.audit import log_row
from fca_rag.config import HANDBOOK_HOME_URL
from fca_rag.generate.answer import AnswerResult
from fca_rag.generate.citations import Sentence
from fca_rag.retrieval.retriever import RetrievalResult


def _result(question):
    return AnswerResult(
        question=question, answer="Firms must keep policies [SYSC 6.1.1R].", refused=False, refusal_reason="",
        draft="Firms must keep policies [SYSC 6.1.1R]. Fines are unlimited.",
        sentences=[Sentence(1, "Firms must keep policies [SYSC 6.1.1R].", ["SYSC 6.1.1R"], "cited", "supported"),
                   Sentence(2, "Fines are unlimited.", [], "uncited")],
        retrieved=["SYSC 6.1.1R"], expanded=[], context_refs=["SYSC 6.1.1R"],
        sources=[{"ref": "SYSC 6.1.1R", "type": "R", "via": "search", "chapter_title": "Compliance",
                  "section_title": "Compliance", "url": "https://handbook.fca.org.uk/handbook/sysc6/sysc6s1#p1",
                  "text": "A firm must ..."}],
        llm_calls=[{"role": "answer", "provider": "openai", "model": "m", "input_tokens": 100, "output_tokens": 20,
                    "cost_usd": 0.001, "latency_ms": 5, "text": "", "stop_reason": ""},
                   {"role": "judge", "provider": "openai", "model": "m", "input_tokens": 50, "output_tokens": 10,
                    "cost_usd": 0.0005, "latency_ms": 5, "text": "", "stop_reason": ""}],
        prompt_versions={"answer": "answer_v1@abc"}, timings_ms={"total": 1234.0},
    )


class FakeLLM:
    provider, model = "openai", "m"


class FakeAnswerer:
    llm = judge = FakeLLM()

    def __init__(self):
        self.modes = []

    def retrieve(self, question, mode):
        self.modes.append(mode)
        return RetrievalResult(question, mode, [])

    def answer(self, question, mode, retrieval):
        return _result(question)


class FakeConn:
    """Answers the handful of queries the app makes; records request_log inserts."""

    def __init__(self, store):
        self.store = store
        self._rows = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        s = " ".join(sql.split())
        if s.startswith("INSERT INTO request_log"):
            cols = s.split("(", 1)[1].split(")", 1)[0].split(", ")
            self.store.append(dict(zip(cols, params)))
            self._rows = [{"id": len(self.store)}]
        elif "FROM index_meta" in s:
            self._rows = [{"key": "built_at", "value": "2026-10-25T00:00:00+00:00"}]
        elif "FROM chunks" in s:
            self._rows = [{"id": 7}, {"id": 8}]
        elif "count(*)" in s:
            self._rows = [{"n": 3729}]
        else:
            self._rows = []
        return self

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return self._rows

    def commit(self):
        pass


def make_client():
    store, answerer = [], FakeAnswerer()
    app = create_app(answerer=answerer, db=lambda: FakeConn(store))
    return TestClient(app), store, answerer


def test_ask_returns_checked_answer_sources_and_flags():
    client, store, answerer = make_client()
    with client:
        r = client.post("/ask", json={"question": "What does SYSC 6.1.1R require?", "mode": "hybrid"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Firms must keep policies [SYSC 6.1.1R]." and body["log_id"] == 1
    assert body["sources"][0]["type_label"] == "rule"
    assert body["sources"][0]["link"] == HANDBOOK_HOME_URL  # T&Cs clause 40: home page only
    assert [f["status"] for f in body["flagged"]] == ["uncited"]
    assert body["cost_usd"] == 0.0015 and answerer.modes == ["hybrid"]


def test_every_request_is_written_to_the_audit_log():
    client, store, _ = make_client()
    with client:
        client.post("/ask", json={"question": "What does SYSC 6.1.1R require?"})
    [row] = store
    assert row["question"] == "What does SYSC 6.1.1R require?" and row["retrieval_mode"] == "hybrid_rerank"
    assert row["chunk_ids"] == [7, 8] and row["context_refs"] == ["SYSC 6.1.1R"]
    assert row["models"] == ["openai:m"] and (row["input_tokens"], row["output_tokens"]) == (150, 30)
    assert row["index_built_at"] == "2026-10-25T00:00:00+00:00"
    assert row["refused"] is False and row["answer"].endswith("[SYSC 6.1.1R].")
    assert json.dumps(row["sentences"].obj)  # stored as JSON


def test_request_validation():
    client, _, _ = make_client()
    with client:
        assert client.post("/ask", json={"question": ""}).status_code == 422
        assert client.post("/ask", json={"question": "valid question", "mode": "nope"}).status_code == 422


def test_health():
    client, _, _ = make_client()
    with client:
        h = client.get("/health").json()
    assert h["status"] == "ok" and h["provisions"] == 3729 and h["answer_model"] == "openai:m"


def test_log_row_records_cost_tokens_and_prompts():
    row = log_row(_result("q"), "vector", [1, 2], "t0", "127.0.0.1")
    assert row["cost_usd"] == 0.0015 and row["latency_ms"] == 1234.0
    assert row["prompt_versions"] == {"answer": "answer_v1@abc"} and row["client"] == "127.0.0.1"
    assert row["sentences"][1]["status"] == "uncited"
