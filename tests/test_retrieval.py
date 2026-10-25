"""Retrieval units that do not need the database or models."""

import pytest

from fca_rag.eval.retrieval import percentile, recall_at, reciprocal_rank
from fca_rag.retrieval.fusion import collapse, rrf
from fca_rag.retrieval.lookup import find_mentions

KNOWN = {
    "SYSC 6.1.1": "SYSC 6.1.1R",
    "COBS 9A.2.1": "COBS 9A.2.1R",
    "PRIN 2A.2.8": "PRIN 2A.2.8R",
    "SYSC 6.1.1D": "SYSC 6.1.1DG",
}


def test_collapse_keeps_best_rank_per_provision():
    assert collapse(["A", "B", "A", "C", "B"]) == ["A", "B", "C"]


def test_rrf_rewards_agreement():
    fused = rrf([["A", "B", "C"], ["B", "A", "D"]])
    assert [r for r, _ in fused][:2] in (["A", "B"], ["B", "A"])
    assert dict(fused)["A"] == pytest.approx(1 / 61 + 1 / 62)
    assert [r for r, _ in fused][-2:] == ["C", "D"]  # single-list items, tie broken by ref


@pytest.mark.parametrize(
    "question, expected",
    [
        ("What does SYSC 6.1.1R require?", [("SYSC 6.1.1R", "provision", True)]),
        ("explain cobs 9a.2.1", [("COBS 9A.2.1R", "provision", True)]),
        ("Summarise prin 2a.2.8.", [("PRIN 2A.2.8R", "provision", True)]),
        ("What about SYSC 6.1.1DG?", [("SYSC 6.1.1DG", "provision", True)]),
        ("What does SYSC 15A.2 say?", [("SYSC 15A.2", "section", False)]),
        ("Is COBS 4 relevant?", [("COBS 4", "chapter", False)]),
        ("Does SYSC 99.1.1R exist?", [("SYSC 99.1.1R", "provision", False)]),
        ("See GEN 2.2 for that", [("GEN 2.2", "section", False)]),
        ("fit 2.1 and fund 3 are just words", []),
        ("Compare SYSC 6.1.1R and COBS 9A.2.1", [("SYSC 6.1.1R", "provision", True), ("COBS 9A.2.1R", "provision", True)]),
    ],
)
def test_find_mentions(question, expected):
    assert [(m.ref, m.level, m.resolved) for m in find_mentions(question, KNOWN)] == expected


def test_recall_any_vs_all():
    ranked = ["A", "B", "C", "D", "E", "F"]
    assert recall_at(ranked, ["F", "C"], "any", 5) == 1.0
    assert recall_at(ranked, ["F", "C"], "all", 5) == 0.5
    assert recall_at(ranked, ["Z"], "any", 5) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(["A", "B", "C"], ["C", "B"]) == 0.5
    assert reciprocal_rank(["A"], ["B"]) == 0.0
    assert reciprocal_rank(["x"] * 10 + ["B"], ["B"]) == 0.0  # beyond @10


def test_percentile():
    assert percentile([5, 1, 3, 2, 4], 50) == 3
    assert percentile(list(range(1, 101)), 95) == 95
    assert percentile([], 50) == 0.0
