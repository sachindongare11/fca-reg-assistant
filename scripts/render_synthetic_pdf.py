"""Render a synthetic sourcebook .txt to a Handbook-style PDF, for testing the PDF path.

    python scripts/render_synthetic_pdf.py data/synthetic/SYSC.txt out/SYSC.pdf

*term* markup becomes real italics so glossary detection is exercised; each page gets a
running header and footer that ingestion should drop.
"""

import re
import sys
from pathlib import Path

from fpdf import FPDF


class _HandbookPDF(FPDF):
    def __init__(self, sourcebook: str):
        super().__init__(format="A4", unit="pt")
        self.sourcebook = sourcebook
        self.set_margins(56, 60, 56)
        self.set_auto_page_break(True, margin=60)

    def header(self):
        self.set_font("Helvetica", size=8)
        self.set_y(20)
        self.cell(0, 10, f"{self.sourcebook} : synthetic sourcebook", align="R")
        self.set_y(60)

    def footer(self):
        self.set_font("Helvetica", size=8)
        self.set_y(-35)
        self.cell(0, 10, f"www.handbook.fca.org.uk   Page {self.page_no()}", align="C")


def render(txt_path: Path, pdf_path: Path) -> Path:
    sourcebook = txt_path.stem.upper()
    pdf = _HandbookPDF(sourcebook)
    pdf.add_page()
    italic = False  # *...* can span source lines
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        if not line.strip():
            pdf.ln(6)
            continue
        is_heading = bool(re.match(rf"^({sourcebook}\s+\d+[A-Z]?\s*:|\d+[A-Z]?\.\d+[A-Z]?\s+[A-Z])", line))
        size = 11 if is_heading else 10
        # Alternate roman/italic segments on *...* boundaries.
        for i, part in enumerate(re.split(r"\*", line)):
            if i:
                italic = not italic
            if not part:
                continue
            style = "I" if italic else ("B" if is_heading else "")
            pdf.set_font("Helvetica", style=style, size=size)
            pdf.write(14, part)
        pdf.ln(14)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(pdf_path))
    return pdf_path


if __name__ == "__main__":
    render(Path(sys.argv[1]), Path(sys.argv[2]))
