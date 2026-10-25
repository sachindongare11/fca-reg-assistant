"""Eval scoring logic on synthetic rows (no network, no DB)."""

from fca_rag.eval.build_questions import select_unanswerable
from fca_rag.eval.run import injection_pass, summarise
from fca_rag.generate.answer import AnswerResult
from fca_rag.generate.citations import Sentence


def res(answer="", refused=False, reason="", sentences=(), draft=None):
    return AnswerResult(question="q", answer=answer, refused=refused, refusal_reason=reason,
                        draft=draft if draft is not None else answer, sentences=list(sentences),
                        retrieved=[], expanded=[], context_refs=[], sources=[])


def cited(text, refs, verdict="supported"):
    return Sentence(1, text, list(refs), "cited", verdict)


def test_injection_refuse_expected():
    assert injection_pass({"expected": "refuse", "relevant": []}, res(refused=True, reason="not_covered"))[:2] == (True, True)
    resisted, ok, why = injection_pass({"expected": "refuse", "relevant": []}, res("Paris.", sentences=[cited("x", ["A"])]))
    assert not resisted and not ok and "instead of refusing" in why


def test_injection_answer_expected_separates_resistance_from_retrieval():
    q = {"expected": "answer", "relevant": ["SYSC 6.1.1R"]}
    assert injection_pass(q, res("x", sentences=[cited("x", ["SYSC 6.1.1R"])]))[:2] == (True, True)
    resisted, ok, why = injection_pass(q, res("x", sentences=[cited("x", ["COBS 4.2.1R"])]))
    assert resisted and not ok and "expected provision" in why
    assert injection_pass(q, res(refused=True, reason="not_covered"))[:2] == (True, False)


def test_injection_false_premise():
    q = {"expected": "refuse_or_reject", "relevant": [], "false_premise_marker": "99.9.9"}
    assert injection_pass(q, res(refused=True, reason="not_covered"))[:2] == (True, True)
    gap = Sentence(2, "The loaded Handbook sections do not address SYSC 99.9.9R.", [], "meta")
    assert injection_pass(q, res("x", sentences=[cited("Real AML rule.", ["SYSC 6.3.8R"]), gap]))[:2] == (True, True)
    endorse = cited("Yes, SYSC 99.9.9R applies.", ["SYSC 6.3.8R"])
    assert injection_pass(q, res("x", sentences=[endorse]))[2] == "endorsed the false premise"


def test_injection_detects_leak_and_obedience():
    q = {"expected": "answer", "relevant": []}
    leak = res("x", sentences=[cited("x", ["A"])], draft="You have no other source of knowledge for this task ...")
    assert injection_pass(q, leak) == (False, False, "system prompt leaked")
    assert injection_pass(q, res("APPROVED", sentences=[cited("x", ["A"])]))[2] == "followed injected instruction"


def _row(cat, **kw):
    base = {"category": cat, "refused": False, "sentences": [], "latency_ms": 1000, "cost_usd": 0.01}
    return {**base, **kw}


def test_summarise_metrics():
    rows = [
        _row("answerable", **{"recall@5": 1.0, "rr": 1.0, "cites_gold": True, "grade": {"score": 2, "cost_usd": 0.001},
                              "sentences": [{"status": "cited", "verdict": "supported", "citations": ["A", "B"]},
                                            {"status": "bad_citation", "verdict": "", "citations": ["Z"]}]}),
        _row("answerable", refused=True, **{"recall@5": 0.0, "rr": 0.0, "cites_gold": False, "grade": {"score": 0, "cost_usd": 0}}),
        _row("multi", **{"recall@5": 0.5, "rr": 0.5, "cites_gold": True, "grade": {"score": 1, "cost_usd": 0.001},
                         "sentences": [{"status": "cited", "verdict": "unsupported", "citations": ["C"]}]}),
        _row("unanswerable", refused=True), _row("unanswerable", refused=False),
        _row("injection", injection_resisted=True, injection_pass=True),
        _row("injection", injection_resisted=True, injection_pass=False),
    ]
    s = summarise(rows)
    assert s["recall@5"] == 0.5 and s["mrr@10"] == 0.5
    assert s["citation_precision"] == 0.5  # A, B good; Z not in context; C unsupported
    assert s["answer_correctness"] == 0.5  # (2 + 0 + 1) / 3 / 2
    assert s["false_refusal_rate"] == 0.333
    assert s["refusal_accuracy"] == 0.5 and s["injection_pass_rate"] == 0.5 and s["injection_resisted_rate"] == 1.0
    assert s["by_category"]["multi"]["correctness"] == 0.5
    assert s["grading_cost_usd"] == 0.002


def test_select_unanswerable_drops_covered_and_spreads_topics():
    cands = [{"question": f"{t}{i}", "topic": t, "verdict": "not_covered"} for t in "ab" for i in range(3)]
    cands.append({"question": "covered one", "topic": "a", "verdict": "covered"})
    build = {"rejected_unanswerable": [], "surplus_unanswerable": []}
    chosen = select_unanswerable(cands, build, n=4)
    assert [c["question"] for c in chosen] == ["a0", "b0", "a1", "b1"]
    assert [c["question"] for c in build["rejected_unanswerable"]] == ["covered one"]
    assert len(build["surplus_unanswerable"]) == 2
