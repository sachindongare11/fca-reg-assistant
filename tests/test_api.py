"""API mapping, tested on hand-written responses in the documented shape (no FCA text)."""

import json

import pytest

from fca_rag.ingest import dangling_refs
from fca_rag.ingest.api import html_to_text, ingest_api, split_name
from fca_rag.ingest.refs import resolve_ref


def _rec(id_, name, type_, content, section="SYSC 6.1 Compliance", pid=None):
    return {
        "Id": id_, "ProvisionName": name, "ProvisionType": type_, "ProvisionId": pid or f"p{id_}",
        "Content": content, "ProvisionDate": "2025-01-01", "SubSectionName": "",
        "SectionName": section, "ChapterName": "SYSC 6 Compliance, audit and crime",
        "SourcebookName": "SYSC Systems and Controls", "BlockName": "High Level Standards",
        "HandbookTreeHierarchy": "", "TimeLine": "2025-01-01",
        "metaData": [{"Tag": "Legal Instruments", "link": "x.pdf", "name": "FCA 2099/1 - 01/01/2099"},
                     {"Tag": "Consultation Papers", "link": "y.pdf", "name": "CP99/1"}],
    }


GLOSS = '<a class="autodeftext" href="/glossary/G430"> firm</a>'


@pytest.fixture
def cache(tmp_path):
    tree = {"generated_at": "2025-01-01", "tree": [{
        "name": "High Level Standards", "type": "blocks", "entityId": "b1", "parts": [{
            "name": "SYSC Systems and Controls", "type": "sourcebook", "contains": "SYSC", "entityId": "sysc",
            "parts": [{"name": "SYSC 6 Compliance, audit and crime", "type": "chapter", "entityId": "sysc6", "parts": [
                {"name": "SYSC 6.1 Compliance", "type": "section", "entityId": "sysc6s1", "parts": []},
                {"name": "SYSC 6 Annex 1 Worked table", "type": "section", "entityId": "sysc6s9", "parts": []},
            ]}],
        }],
    }]}
    records = [
        _rec(1, "SYSC 6.1.1", "Rules", f"<p>A{GLOSS} must keep a policy.</p>"),
        _rec(2, "SYSC 6.1.1D", "Guidance",
             '<p>See <a href="/handbook/sysc6/sysc6s1#p1"><span class="xref xrefout">SYSC 6.1.1R</span></a> '
             'and <span class="xref">SYSC 6.1.2-AR</span>, also 6.1.9R and COBS 4.2.1R.</p>'),
        _rec(3, "SYSC 6.1.2-A", "Rules", f"<div><p>(1) A{GLOSS}'s duty;</p><p>(2) second.</p></div>"),
        _rec(4, "SYSC 6.1.3", "Evidential Provisions", "<p>Evidence.</p>"),
        _rec(5, "SYSC 6 Annex 1", "Guidance",
             '<table><tr><th>Col A</th><th>Col B</th></tr><tr><td>x</td><td>y&nbsp;z</td></tr></table>',
             section="SYSC 6 Annex 1 Worked table"),
        _rec(6, "SYSC 6.1.4", "", "<p>Mixed annex.</p>"),
        _rec(7, "SYSC 6.1.5", "UK Legislation", "<p>Article.</p>"),
        _rec(8, "SYSC 6.1.6", "Guidance", '<div class="note"></div>'),
        _rec(9, "SYSC 6.1.3", "Evidential Provisions", "<p>Evidence.</p>"),
    ]
    (tmp_path / "chapters").mkdir()
    (tmp_path / "tree.json").write_text(json.dumps(tree))
    (tmp_path / "chapters_index.json").write_text(json.dumps([["SYSC", "sysc6", "SYSC 6"], ["SYSC", "syscsch4", "Sch 4"]]))
    (tmp_path / "chapters" / "sysc6.json").write_text(json.dumps({"provision": records}))
    return tmp_path


def test_refs_types_and_hierarchy(cache):
    provisions, report = ingest_api(cache)
    by = {p.ref: p for p in provisions}
    assert list(by) == ["SYSC 6.1.1R", "SYSC 6.1.1DG", "SYSC 6.1.2-AR", "SYSC 6.1.3E", "SYSC 6 Annex 1G"]
    p = by["SYSC 6.1.1R"]
    assert (p.chapter, p.chapter_title, p.section, p.section_title) == ("6", "Compliance, audit and crime", "6.1", "Compliance")
    assert by["SYSC 6 Annex 1G"].section == "6 Annex 1"
    assert report.by_type == {"R": 2, "G": 2, "E": 1}


def test_skips_are_reported(cache):
    _, report = ingest_api(cache)
    assert report.unknown_types == {"(blank)": 1, "UK Legislation": 1}
    assert any("SYSC 6.1.6: empty content" in w for w in report.warnings)
    assert any("SYSC 6.1.3: identical duplicate" in w for w in report.warnings)
    assert any("syscsch4" in w for w in report.warnings)


def test_cross_refs_from_links_and_text_resolved_against_known(cache):
    by = {p.ref: p for p in ingest_api(cache)[0]}
    # 6.1.1D + G is a real provision; links and plain-text refs both captured.
    assert by["SYSC 6.1.1DG"].cross_refs == ["SYSC 6.1.1R", "SYSC 6.1.2-AR", "SYSC 6.1.9R", "COBS 4.2.1R"]
    # COBS is a loaded sourcebook but absent from this fixture, so it is unresolved too.
    assert dangling_refs(list(by.values())) == {"SYSC 6.1.1DG": ["SYSC 6.1.9R", "COBS 4.2.1R"]}


def test_glossary_ids_aligned_with_terms(cache):
    by = {p.ref: p for p in ingest_api(cache)[0]}
    p = by["SYSC 6.1.2-AR"]
    assert p.glossary_ids == ["G430"] and p.glossary_terms == ["firm"]
    assert p.text == "(1) A *firm*'s duty;\n(2) second."


def test_url_metadata_and_source(cache):
    by = {p.ref: p for p in ingest_api(cache)[0]}
    p = by["SYSC 6.1.1R"]
    assert p.url == "https://handbook.fca.org.uk/handbook/sysc6/sysc6s1#p1"
    assert by["SYSC 6 Annex 1G"].url.endswith("/sysc6/sysc6s9#p5")
    assert p.instruments == ["FCA 2099/1 - 01/01/2099"]
    assert p.effective_date == "2025-01-01" and p.source == "api" and not p.synthetic


def test_html_to_text_table_and_glossary():
    parts = html_to_text(
        '<p>A<a class="autodeftext" href="/glossary/G1"> retail client </a>may ask.</p>'
        "<table><tr><td>a</td><td>b</td></tr><tr><td>c</td><td></td></tr></table>"
    )
    assert parts.text == "A *retail client* may ask.\na | b\nc |"
    assert parts.glossary == [("G1", "retail client")]


@pytest.mark.parametrize(
    "name, expected",
    [
        ("SYSC 6.1 Compliance", ("6.1", "Compliance")),
        ("SYSC 1.1A Application", ("1.1A", "Application")),
        ("COBS 4.5ZA Something", ("4.5ZA", "Something")),
        ("SYSC TP 1 Transitional", ("TP 1", "Transitional")),
        ("COBS 10 Annex 1 Assessing (see COBS 10.2.9G)", ("10 Annex 1", "Assessing (see COBS 10.2.9G)")),
        ("SYSC 10A Recording", ("10A", "Recording")),
    ],
)
def test_split_name(name, expected):
    assert split_name(name) == expected


def test_resolve_ref_ambiguous_type_letter():
    known = {"SYSC 6.1.1D": "SYSC 6.1.1DG", "SYSC 6.1.1": "SYSC 6.1.1R"}
    assert resolve_ref("SYSC 6.1.1DG", known) == "SYSC 6.1.1DG"
    assert resolve_ref("SYSC 6.1.1 R", known) == "SYSC 6.1.1R"
    assert resolve_ref("SYSC 6.1.1R", known) == "SYSC 6.1.1R"
    assert resolve_ref("GEN 2.2", known) == "GEN 2.2"
    assert resolve_ref("not a ref", known) is None


@pytest.mark.parametrize(
    "name, api_type, expected",
    [
        ("SYSC 6.1.1", "Rules", "SYSC 6.1.1R"),
        ("COBS 4 Annex 1R", "Rules", "COBS 4 Annex 1R"),
        ("COBS 10 Annex 1", "Guidance", "COBS 10 Annex 1G"),
        ("COBS 19.5.19 G", "Guidance", "COBS 19.5.19G"),
        ("SYSC 3.2.6G", "Guidance", "SYSC 3.2.6GG"),
    ],
)
def test_full_ref(name, api_type, expected):
    from fca_rag.ingest.api import full_ref

    assert full_ref(name, api_type) == expected
