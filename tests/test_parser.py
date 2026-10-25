import re
import textwrap

from fca_rag.ingest import dangling_refs, ingest_synthetic
from fca_rag.ingest.parser import HandbookParser


def parse(text: str, sourcebook: str = "SYSC"):
    lines = textwrap.dedent(text).strip("\n").splitlines()
    return HandbookParser(sourcebook, "synthetic", "test.txt").parse(lines)


BASIC = """
SYSC 6: Compliance, internal audit and financial crime
6.1 Compliance
6.1.1 R A *firm* must establish, implement and maintain adequate
policies and procedures.
6.1.2 G Guidance about 6.1.1R:
(1) first point that wraps
onto a second line;
(2) second point.
6.2 Internal audit
6.2.1 E Evidence of compliance with SYSC 6.1.1R.
SYSC 7: Risk control
7.1 Risk control
7.1.1 D A direction.
"""


def test_basic_structure_and_types():
    provisions, report = parse(BASIC)
    assert [p.ref for p in provisions] == ["SYSC 6.1.1R", "SYSC 6.1.2G", "SYSC 6.2.1E", "SYSC 7.1.1D"]
    assert [p.type for p in provisions] == ["R", "G", "E", "D"]
    assert report.by_type == {"R": 1, "G": 1, "E": 1, "D": 1}
    assert report.warnings == []


def test_titles_carried_into_every_provision():
    provisions, _ = parse(BASIC)
    p = provisions[2]
    assert (p.chapter, p.chapter_title) == ("6", "Compliance, internal audit and financial crime")
    assert (p.section, p.section_title) == ("6.2", "Internal audit")
    assert provisions[3].chapter_title == "Risk control"


def test_wrapped_lines_joined_and_subparagraphs_kept():
    provisions, _ = parse(BASIC)
    assert provisions[0].text == (
        "A *firm* must establish, implement and maintain adequate policies and procedures."
    )
    assert provisions[1].text == (
        "Guidance about 6.1.1R:\n(1) first point that wraps onto a second line;\n(2) second point."
    )


def test_no_text_crosses_provision_boundary():
    provisions, _ = parse(BASIC)
    for p in provisions:
        assert not re.search(r"^\d+\.\d+\.\d+\s+[RGED]\b", p.text, re.M), p.ref
        assert "Internal audit" not in p.text and "Risk control" not in p.text


def test_cross_refs_and_glossary_metadata():
    provisions, _ = parse(BASIC)
    assert provisions[1].cross_refs == ["SYSC 6.1.1R"]
    assert provisions[2].cross_refs == ["SYSC 6.1.1R"]
    assert provisions[0].glossary_terms == ["firm"]


def test_wrapped_inline_ref_is_not_a_new_provision():
    provisions, _ = parse(
        """
        SYSC 6: Compliance
        6.1 Compliance
        6.1.3 R The officer reports as required by SYSC
        6.1.2R and also under
        6.1.9R which comes later.
        6.1.4 G Next provision.
        """
    )
    assert [p.ref for p in provisions] == ["SYSC 6.1.3R", "SYSC 6.1.4G"]
    assert provisions[0].cross_refs == ["SYSC 6.1.2R", "SYSC 6.1.9R"]


def test_wrapped_chapter_mention_is_not_a_new_chapter():
    provisions, _ = parse(
        """
        SYSC 6: Compliance
        6.1 Compliance
        6.1.1 R Read this together with
        SYSC 4 General requirements on governance.
        """
    )
    assert len(provisions) == 1
    assert provisions[0].chapter == "6"
    assert "SYSC 4 General requirements" in provisions[0].text


def test_deleted_provision_flagged():
    provisions, _ = parse("SYSC 6: C\n6.1 C\n6.1.1 R [deleted]\n6.1.2 G Live.")
    assert provisions[0].deleted and not provisions[1].deleted


def test_unknown_type_reported_not_dropped_silently():
    provisions, report = parse("COBS 4: C\n4.1 C\n4.1.1 UK Onshored text.\n4.1.2 R Rule.", "COBS")
    assert [p.ref for p in provisions] == ["COBS 4.1.2R"]
    assert report.unknown_types == {"UK": 1}
    assert any("unknown provision type" in w for w in report.warnings)


def test_noise_annex_and_orphans():
    provisions, report = parse(
        """
        Intro text before anything.
        SYSC 6: Compliance
        6.1 Compliance
        6.1.1 R Rule text
        Page 3 of 40
        continues here.
        SYSC 6 Annex 1 Some table
        table row 1
        6.2 Internal audit
        6.2.1 R Audit rule.
        """
    )
    assert provisions[0].text == "Rule text continues here."
    assert report.noise_lines == 1
    assert report.skipped_blocks == ["SYSC 6 Annex 1 Some table"]
    assert report.orphan_lines == ["Intro text before anything."]
    assert [p.ref for p in provisions] == ["SYSC 6.1.1R", "SYSC 6.2.1R"]


def test_sourcebook_prefixed_headers():
    provisions, _ = parse("SYSC 6: Compliance\nSYSC 6.1 Compliance\nSYSC 6.1.1 R Text.")
    assert provisions[0].ref == "SYSC 6.1.1R" and provisions[0].section_title == "Compliance"


def test_letter_suffixed_numbers():
    provisions, _ = parse("SYSC 10A: Recording\n10A.1 Application\n10A.1.1 R A.\n10A.1.1A G B.")
    assert [p.ref for p in provisions] == ["SYSC 10A.1.1R", "SYSC 10A.1.1AG"]


def test_synthetic_corpus_invariants():
    provisions, report = ingest_synthetic()
    refs = [p.ref for p in provisions]
    assert len(refs) == len(set(refs))
    assert set(report.by_type) == {"R", "G", "E", "D"}
    assert {p.sourcebook for p in provisions} == {"PRIN", "SYSC", "COBS"}
    assert all(p.synthetic and p.chapter_title and p.section_title for p in provisions)
    assert all(p.text for p in provisions)
    assert report.orphan_lines == [] and report.warnings == []
    assert dangling_refs(provisions) == {}
