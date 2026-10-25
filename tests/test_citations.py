import pytest

from fca_rag.generate.citations import (
    check_citations,
    extract_citations,
    is_not_covered,
    rebuild,
    split_sentences,
)

CTX = {"SYSC 6.1.1R", "SYSC 6.1.4G", "COBS 4.2.1R"}


def statuses(answer: str, ctx=CTX):
    return [(s.text, s.status, s.citations) for s in check_citations(split_sentences(answer), ctx)]


def test_split_keeps_refs_intact_and_citation_with_its_sentence():
    s = split_sentences(
        "A firm must have compliance policies [SYSC 6.1.1R]. Guidance adds detail [SYSC 6.1.4G]. "
        "Promotions must be fair [COBS 4.2.1R]."
    )
    assert [x.text for x in s] == [
        "A firm must have compliance policies [SYSC 6.1.1R].",
        "Guidance adds detail [SYSC 6.1.4G].",
        "Promotions must be fair [COBS 4.2.1R].",
    ]


def test_split_citation_after_full_stop():
    s = split_sentences("First claim. [SYSC 6.1.1R] Second claim [COBS 4.2.1R].")
    assert [x.text for x in s] == ["First claim. [SYSC 6.1.1R]", "Second claim [COBS 4.2.1R]."]


def test_split_trailing_citation_after_full_stop_at_line_end():
    s = split_sentences("Claim one. [SYSC 6.1.1R] [COBS 4.2.1R]\nClaim two [SYSC 6.1.4G].")
    assert [x.text for x in s] == ["Claim one. [SYSC 6.1.1R] [COBS 4.2.1R]", "Claim two [SYSC 6.1.4G]."]


def test_split_abbreviations_and_bullets():
    s = split_sentences("This applies, e.g. to banks [SYSC 6.1.1R].\n- Bullet one [COBS 4.2.1R].\n- Bullet two.")
    assert [x.text for x in s] == ["This applies, e.g. to banks [SYSC 6.1.1R].", "- Bullet one [COBS 4.2.1R].", "- Bullet two."]
    assert [x.line for x in s] == [0, 1, 2]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("x [SYSC 6.1.1R]", ["SYSC 6.1.1R"]),
        ("x [SYSC 6.1.1R] [COBS 4.2.1R]", ["SYSC 6.1.1R", "COBS 4.2.1R"]),
        ("x [SYSC 6.1.1R; COBS 4.2.1R]", ["SYSC 6.1.1R", "COBS 4.2.1R"]),
        ("x [SYSC 6.1.1R, SYSC 6.1.1R]", ["SYSC 6.1.1R"]),
        ("x [COBS 10 Annex 1G]", ["COBS 10 Annex 1G"]),
        ("see note [1] and [a]", []),
    ],
)
def test_extract_citations(text, expected):
    assert extract_citations(text) == expected


def test_check_statuses():
    out = statuses(
        "Firms need these policies:\n"
        "- compliance policies [SYSC 6.1.1R].\n"
        "- something cited wrongly [SYSC 9.9.9R].\n"
        "- an uncited claim.\n"
        "The loaded Handbook sections do not address penalties."
    )
    assert [o[1] for o in out] == ["meta", "cited", "bad_citation", "uncited", "meta"]


def test_citation_matching_is_case_and_space_insensitive():
    [(_, status, cites)] = statuses("Claim [sysc  6.1.1r].")
    assert status == "cited" and cites == ["SYSC 6.1.1R"]


def test_one_bad_citation_fails_the_sentence():
    [(_, status, _)] = statuses("Claim [SYSC 6.1.1R] [PRIN 2.1.1R].")
    assert status == "bad_citation"


def test_rebuild_keeps_only_kept_sentences_and_line_structure():
    sents = check_citations(split_sentences("Lead-in:\n- A [SYSC 6.1.1R]. B [COBS 4.2.1R].\n- C [SYSC 6.1.4G]."), CTX)
    verdicts = {2: "supported", 3: "unsupported", 4: "partial"}
    for s in sents:
        s.verdict = verdicts.get(s.id, "")
    assert rebuild(sents) == "Lead-in:\n- A [SYSC 6.1.1R].\n- C [SYSC 6.1.4G]."


@pytest.mark.parametrize("text, expected", [
    ("NOT_COVERED", True), ("NOT_COVERED.", True), (" NOT_COVERED\n", True),
    ("The answer is NOT_COVERED by...", False), ("A firm must [SYSC 6.1.1R].", False),
])
def test_is_not_covered(text, expected):
    assert is_not_covered(text) is expected


def test_list_items_inherit_lead_in_citations_and_context():
    out = check_citations(split_sentences(
        "The guidance says the policy should cover the following [SYSC 6.1.4G]:\n"
        "- resource requirements;\n"
        "- recovery priorities [SYSC 6.1.1R].\n"
        "A separate paragraph without citation."
    ), CTX)
    lead, item1, item2, para = out
    assert lead.status == "cited" and not lead.list_item
    assert (item1.status, item1.citations, item1.inherited, item1.context) == ("cited", ["SYSC 6.1.4G"], True, lead.text)
    assert (item2.citations, item2.inherited, item2.context) == (["SYSC 6.1.1R"], False, lead.text)
    assert para.status == "uncited" and para.context == ""


def test_list_items_under_uncited_lead_in_get_context_but_no_citations():
    out = check_citations(split_sentences("A firm must not:\n- request warranties [SYSC 6.1.1R];\n- do other things."), CTX)
    assert out[0].status == "meta"
    assert out[1].context == "A firm must not:" and out[1].status == "cited"
    assert out[2].status == "uncited" and out[2].context == "A firm must not:"


def test_lead_in_resets_after_plain_paragraph():
    out = check_citations(split_sentences("List [SYSC 6.1.1R]:\n- a.\nNew paragraph [COBS 4.2.1R].\n- b."), CTX)
    assert out[1].inherited and out[3].context == "" and out[3].status == "uncited"


def test_bare_yes_no_joins_following_sentence():
    s = split_sentences("Yes. A firm may do this [SYSC 6.1.1R]. No further steps are needed [COBS 4.2.1R].")
    assert [x.text for x in s] == ["Yes. A firm may do this [SYSC 6.1.1R].", "No further steps are needed [COBS 4.2.1R]."]


def test_list_cited_once_at_its_end_covers_every_item_and_long_lead_in():
    out = check_citations(split_sentences(
        "The guidance expects these responsibilities to go to a non-executive director, or for a partnership a "
        "partner without management responsibilities, as follows:\n"
        "- (f) development of members of the governing body;\n"
        "- (j) internal audit oversight; and\n"
        "- (n) whistleblowers' champion. [SYSC 6.1.4G]"
    ), CTX)
    assert [x.status for x in out] == ["cited"] * 4
    assert all(x.citations == ["SYSC 6.1.4G"] for x in out) and [x.inherited for x in out] == [True, True, True, False]


def test_middle_citation_does_not_cover_other_items():
    out = check_citations(split_sentences("Points:\n- one [SYSC 6.1.1R];\n- two."), CTX)
    assert [x.status for x in out] == ["meta", "cited", "uncited"]


def test_full_stop_inside_quotation_does_not_split():
    s = split_sentences('It permits this wording: “Nothing precludes [name of worker] from disclosure. This includes '
                        'earlier matters.” [SYSC 6.1.4G] A second sentence [SYSC 6.1.1R].')
    assert len(s) == 2 and s[0].text.endswith("[SYSC 6.1.4G]")


def test_bare_yes_in_list_item_joins_following_sentence():
    s = split_sentences("- Yes. The rule covers it [SYSC 6.1.1R].")
    assert [x.text for x in s] == ["- Yes. The rule covers it [SYSC 6.1.1R]."] and s[0].list_item
