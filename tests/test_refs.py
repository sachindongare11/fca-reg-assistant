import pytest

from fca_rag.ingest.refs import Ref, extract_cross_refs, extract_glossary_terms, find_refs, parse_ref


@pytest.mark.parametrize(
    "text, expected",
    [
        ("SYSC 6.1.1R", Ref("SYSC", "6.1.1", "R")),
        ("SYSC 6.1.1 R", Ref("SYSC", "6.1.1", "R")),
        ("sysc 6.1.1r", Ref("SYSC", "6.1.1", "R")),
        ("COBS 4.2.1", Ref("COBS", "4.2.1", None)),
        ("SYSC 10A.1.1R", Ref("SYSC", "10A.1.1", "R")),
        ("COBS 9.2.6E", Ref("COBS", "9.2.6", "E")),
        ("SYSC 6.1", Ref("SYSC", "6.1", None)),
        ("PRIN 2", Ref("PRIN", "2", None)),
    ],
)
def test_parse_ref(text, expected):
    assert parse_ref(text) == expected


@pytest.mark.parametrize("text", ["XYZ 1.2.3R", "SYSC", "6.1.1R", "SYSC 6.1.1R extra"])
def test_parse_ref_rejects(text):
    assert parse_ref(text) is None


def test_ref_str_and_level():
    assert str(Ref("SYSC", "6.1.1", "R")) == "SYSC 6.1.1R"
    assert str(Ref("COBS", "4.2.1")) == "COBS 4.2.1"
    assert Ref("SYSC", "6.1").level == "section"
    assert Ref("SYSC", "6").level == "chapter"


def test_find_refs_in_question():
    refs = find_refs("How does COBS 4.2.1 interact with SYSC 6.1.1R?")
    assert [str(r) for r in refs] == ["COBS 4.2.1", "SYSC 6.1.1R"]


def test_cross_refs_prefixed_and_local():
    text = "Subject to SYSC 6.1.1R, see 6.1.4R and COBS 4.2.1R."
    assert extract_cross_refs(text, "SYSC") == ["SYSC 6.1.1R", "SYSC 6.1.4R", "COBS 4.2.1R"]


def test_cross_refs_local_list_inherits_preceding_sourcebook():
    text = "as set out in COBS 4.2.1R and 4.2.4G"
    assert extract_cross_refs(text, "PRIN") == ["COBS 4.2.1R", "COBS 4.2.4G"]


def test_cross_refs_local_list_with_commas():
    text = "in accordance with SYSC 4.1.1R, 4.1.3R and 4.1.4R"
    assert extract_cross_refs(text, "SYSC") == ["SYSC 4.1.1R", "SYSC 4.1.3R", "SYSC 4.1.4R"]


def test_cross_refs_local_after_prose_uses_own_sourcebook():
    text = "See COBS 4.2.1R. Separately, the requirement in 6.1.3R applies."
    assert extract_cross_refs(text, "SYSC") == ["COBS 4.2.1R", "SYSC 6.1.3R"]


def test_cross_refs_range_endpoints():
    text = "SYSC 6.1.2R to SYSC 6.1.3R"
    assert extract_cross_refs(text, "SYSC") == ["SYSC 6.1.2R", "SYSC 6.1.3R"]


def test_cross_refs_excludes_self_and_dedupes():
    text = "This rule (SYSC 6.1.1R) and SYSC 6.1.2R; see again SYSC 6.1.2R."
    assert extract_cross_refs(text, "SYSC", own_ref="SYSC 6.1.1R") == ["SYSC 6.1.2R"]


def test_cross_refs_chapter_section_and_unloaded_sourcebooks():
    text = "See SUP 15 and FIT 2.1, and the risk chapter SYSC 7."
    assert extract_cross_refs(text, "SYSC") == ["SUP 15", "FIT 2.1", "SYSC 7"]


def test_cross_refs_sub_paragraph_suffix():
    assert extract_cross_refs("The requirement in 6.1.3R(c) need not", "SYSC") == ["SYSC 6.1.3R"]


def test_cross_refs_principles_map_to_prin_2_1_1():
    text = "This supplements Principle 3 and Principles 6 and 7."
    assert extract_cross_refs(text, "SYSC") == ["PRIN 2.1.1R"]


def test_cross_refs_ignore_non_refs():
    text = "within 3.5 per cent, version 2.1.1 of the form, or 12 months"
    assert extract_cross_refs(text, "COBS") == []


def test_glossary_terms():
    text = "A *firm* must tell its *retail clients* and the *firm's* *FCA* contact; *clients'* money."
    assert extract_glossary_terms(text) == ["firm", "retail clients", "fca", "clients"]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("SYSC 6.1.1AR", Ref("SYSC", "6.1.1A", "R")),
        ("SYSC 10A.1.1AG", Ref("SYSC", "10A.1.1A", "G")),
        ("COBS 4.2.1A", Ref("COBS", "4.2.1A", None)),
    ],
)
def test_parse_ref_paragraph_letter_suffix(text, expected):
    assert parse_ref(text) == expected


def test_local_ref_with_letter_suffix():
    assert extract_cross_refs("see 6.1.1AR and 6.1.2R", "SYSC") == ["SYSC 6.1.1AR", "SYSC 6.1.2R"]
