"""Answer pipeline with a fake retriever and scripted fake LLMs (no network)."""

import json

from fca_rag.generate.answer import NOT_COVERED_MESSAGE, UNSUPPORTED_MESSAGE, Answerer
from fca_rag.llm.base import LLM, LLMRefusal, LLMResponse
from fca_rag.retrieval.retriever import Hit, RetrievalResult


class FakeLLM(LLM):
    provider, model = "ollama", "fake"  # ollama => cost 0

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, system, user, *, json_mode=False, max_tokens=4000):
        self.calls.append({"system": system, "user": user, "json_mode": json_mode})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(reply, self.provider, self.model, 100, 20, 1.0)


class FakeRetriever:
    def search(self, question, mode, k, expand):
        hits = [Hit("SYSC 6.1.1R", 1.0, "search", "A firm must keep adequate compliance policies.", "R", "Compliance", "Compliance", "u1"),
                Hit("SYSC 6.1.4G", 0.9, "search", "Guidance on proportionality.", "G", "Compliance", "Compliance", "u2")]
        expanded = [Hit("SYSC 4.1.1R", 0.0, "xref:SYSC 6.1.1R", "Robust governance.", "R", "General", "General", "u3")]
        return RetrievalResult(question, mode, hits, expanded)


def verdicts(*pairs):
    return json.dumps({"verdicts": [{"id": i, "verdict": v, "reason": f"r{i}"} for i, v in pairs]})


def make(answer_replies, judge_replies=()):
    llm, judge = FakeLLM(answer_replies), FakeLLM(judge_replies)
    return Answerer(retriever=FakeRetriever(), llm=llm, judge=judge), llm, judge


def test_supported_answer_passes_through():
    a, llm, judge = make(["Firms must keep compliance policies [SYSC 6.1.1R]."], [verdicts((1, "supported"))])
    r = a.answer("q")
    assert not r.refused and r.answer == "Firms must keep compliance policies [SYSC 6.1.1R]."
    assert r.context_refs == ["SYSC 6.1.1R", "SYSC 6.1.4G", "SYSC 4.1.1R"]
    assert [c["role"] for c in r.llm_calls] == ["answer", "judge"] and r.cost_usd == 0.0
    assert judge.calls[0]["json_mode"] and "SYSC 6.1.1R" in judge.calls[0]["user"]
    assert r.prompt_versions["answer"].startswith("answer_v1@")


def test_context_contains_provisions_and_type():
    a, llm, _ = make(["NOT_COVERED"])
    a.answer("what about X?")
    user = llm.calls[0]["user"]
    assert '<provision ref="SYSC 6.1.4G" type="guidance"' in user
    assert 'cross_referenced_by="SYSC 6.1.1R"' in user
    assert "<question>\nwhat about X?\n</question>" in user


def test_unsupported_and_uncited_sentences_are_stripped():
    draft = ("Firms must keep compliance policies [SYSC 6.1.1R]. "
             "Firms must appoint a chief compliance officer [SYSC 6.1.4G]. "
             "Fines can be unlimited. "
             "Something else [PRIN 2.1.1R].")
    a, _, judge = make([draft], [verdicts((1, "supported"), (2, "unsupported"))])
    r = a.answer("q")
    assert r.answer == "Firms must keep compliance policies [SYSC 6.1.1R]."
    assert {(s.id, s.status, s.verdict) for s in r.flagged} == {(2, "cited", "unsupported"), (3, "uncited", ""), (4, "bad_citation", "")}
    # Only structurally valid sentences are sent to the judge.
    assert "[1]" in judge.calls[0]["user"] and "[2]" in judge.calls[0]["user"] and "[4]" not in judge.calls[0]["user"]


def test_partial_is_kept_but_marked():
    a, _, _ = make(["Policies are required [SYSC 6.1.1R]."], [verdicts((1, "partial"))])
    r = a.answer("q")
    assert r.answer == "Policies are required [SYSC 6.1.1R]." and r.sentences[0].verdict == "partial"


def test_not_covered_refusal_skips_judge():
    a, _, judge = make(["NOT_COVERED"])
    r = a.answer("What is the capital requirement for a crypto exchange?")
    assert r.refused and r.refusal_reason == "not_covered" and r.answer == NOT_COVERED_MESSAGE
    assert judge.calls == []


def test_everything_unsupported_becomes_refusal():
    a, _, _ = make(["Claim [SYSC 6.1.1R]."], [verdicts((1, "unsupported"))])
    r = a.answer("q")
    assert r.refused and r.refusal_reason == "all_unsupported" and r.answer == UNSUPPORTED_MESSAGE


def test_missing_or_garbled_judge_output_fails_closed():
    a, _, _ = make(["Claim [SYSC 6.1.1R]. Other [SYSC 6.1.4G]."], ["not json at all"])
    r = a.answer("q")
    assert r.refused and all(s.verdict == "unsupported" for s in r.sentences)


def test_provider_refusal_is_reported():
    a, _, _ = make([LLMRefusal("anthropic refused (category=cyber)")])
    r = a.answer("q")
    assert r.refused and r.refusal_reason == "provider_refusal"
