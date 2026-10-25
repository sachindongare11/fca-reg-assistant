"""PDF -> marked-up text lines for HandbookParser.

Written against the Handbook's printed sourcebook layout but not yet verified on a real
FCA PDF (we have none until one is downloaded manually into data/raw/). The parse report
lists orphan and noise lines so layout mismatches show up rather than vanish.
"""

import re
from pathlib import Path

import pdfplumber

from fca_rag.config import KNOWN_SOURCEBOOKS

# Running headers/footers live in these bands (points from the page edge).
HEADER_MARGIN = 40
FOOTER_MARGIN = 40


def _is_italic(fontname: str) -> bool:
    return bool(re.search(r"italic|oblique", fontname, re.I))


def _line_to_text(chars: list[dict]) -> str:
    """Rebuild a line from chars, wrapping italic runs in *...* (glossary terms)."""
    out: list[str] = []
    in_italic = False
    prev = None
    for ch in chars:
        italic = _is_italic(ch["fontname"])
        if in_italic and not italic:
            out.append("*")
            in_italic = False
        if prev is not None and ch["x0"] - prev["x1"] > ch.get("size", 10) * 0.25:
            out.append(" ")  # visual gap with no space char
        if italic and not in_italic and not ch["text"].isspace():
            out.append("*")
            in_italic = True
        out.append(ch["text"])
        prev = ch
    if in_italic:
        out.append("*")
    text = re.sub(r"[ \t]+", " ", "".join(out))
    text = re.sub(r"\s+\*(?=\s|[.,;:)]|$)", "*", text)  # "*term *" -> "*term*"
    return text.strip()


def pdf_to_lines(path: Path) -> list[str]:
    lines: list[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            for line in page.extract_text_lines(return_chars=True, strip=True):
                if line["top"] < HEADER_MARGIN or line["bottom"] > page.height - FOOTER_MARGIN:
                    continue
                text = _line_to_text(line["chars"])
                if text:
                    lines.append(text)
    return lines


def detect_sourcebook(path: Path, lines: list[str]) -> str | None:
    """Sourcebook code from the filename (e.g. SYSC.pdf, sysc_2024.pdf), else the content."""
    stem = re.split(r"[^A-Za-z]", path.stem)[0].upper()
    if stem in KNOWN_SOURCEBOOKS:
        return stem
    counts: dict[str, int] = {}
    for line in lines[:400]:
        m = re.match(r"^([A-Z]{2,8})\s+\d+[A-Z]?\s*:", line)
        if m and m[1] in KNOWN_SOURCEBOOKS:
            counts[m[1]] = counts.get(m[1], 0) + 1
    return max(counts, key=counts.get) if counts else None
