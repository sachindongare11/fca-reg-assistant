"""PDF path, tested by rendering synthetic text to PDF and parsing it back."""

import sys
from pathlib import Path

import pytest

from fca_rag.config import SYNTHETIC_DIR
from fca_rag.ingest import ingest_pdfs, ingest_synthetic
from fca_rag.ingest.pdf import detect_sourcebook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from render_synthetic_pdf import render  # noqa: E402


@pytest.fixture(scope="module")
def pdf_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    for txt in SYNTHETIC_DIR.glob("*.txt"):
        render(txt, d / f"{txt.stem}.pdf")
    return d


def test_pdf_matches_text_parse(pdf_dir):
    pdf = {p.ref: p for p in ingest_pdfs(pdf_dir)[0]}
    syn = {p.ref: p for p in ingest_synthetic()[0]}
    assert pdf.keys() == syn.keys()
    for ref, s in syn.items():
        p = pdf[ref]
        assert (p.type, p.chapter_title, p.section_title, p.cross_refs, p.deleted) == (
            s.type, s.chapter_title, s.section_title, s.cross_refs, s.deleted
        ), ref
        assert p.source == "pdf" and not p.synthetic


def test_pdf_text_and_glossary_match_except_adjacent_italics(pdf_dir):
    pdf = {p.ref: p for p in ingest_pdfs(pdf_dir)[0]}
    syn = {p.ref: p for p in ingest_synthetic()[0]}
    mismatched = {r for r in syn if (syn[r].text, syn[r].glossary_terms) != (pdf[r].text, pdf[r].glossary_terms)}
    # Known limitation: "*firm's* *regulated activities*" renders as one italic run.
    assert mismatched == {"PRIN 1.1.3G"}


def test_pdf_headers_and_footers_dropped(pdf_dir):
    provisions, report = ingest_pdfs(pdf_dir)
    assert not any("handbook.fca.org.uk" in p.text or "synthetic sourcebook" in p.text for p in provisions)
    assert report.orphan_lines == []


def test_detect_sourcebook_from_filename_then_content(tmp_path):
    assert detect_sourcebook(tmp_path / "sysc_2024-10.pdf", []) == "SYSC"
    assert detect_sourcebook(tmp_path / "download.pdf", ["COBS 4: Communicating", "COBS 9: Suit"]) == "COBS"
    assert detect_sourcebook(tmp_path / "download.pdf", ["nothing"]) is None


def test_empty_raw_dir_warns(tmp_path):
    provisions, report = ingest_pdfs(tmp_path)
    assert provisions == [] and any("no PDFs" in w for w in report.warnings)
