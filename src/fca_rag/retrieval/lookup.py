"""Direct lookup of rule references written in a question ("what does COBS 4.2.1 say?")."""

import re
from dataclasses import dataclass

from fca_rag.config import LOADED_SOURCEBOOKS
from fca_rag.ingest.refs import PREFIXED_REF_RE, resolve_ref

# Loaded sourcebooks are matched case-insensitively ("cobs 9a.2.1"): ref-like spans after a
# loaded code are upper-cased before matching. Other codes match only as written in upper
# case, so ordinary words like "fit 2" or "fund 3" are not mistaken for refs.
_LOADED_SPAN_RE = re.compile(rf"\b(?:{'|'.join(LOADED_SOURCEBOOKS)})\s+[0-9][\w.\-]*", re.I)


def _normalise(question: str) -> str:
    return _LOADED_SPAN_RE.sub(lambda m: m.group(0).upper(), question)


@dataclass(frozen=True)
class RefMention:
    text: str  # as written, normalised
    level: str  # "provision" | "section" | "chapter"
    ref: str  # canonical: full provision ref, or "SYSC 6.1" / "SYSC 6"
    resolved: bool  # provision exists in the index


def find_mentions(question: str, known: dict[str, str]) -> list[RefMention]:
    """`known` maps "SB number" (upper, no type) to full ref, e.g. "COBS 4.2.1" -> "COBS 4.2.1R"."""
    full_refs = set(known.values())
    out: list[RefMention] = []
    for m in PREFIXED_REF_RE.finditer(_normalise(question)):
        sb, num, typ = m["sb"].upper(), m["num"].upper(), (m["type"] or "").upper()
        text = f"{sb} {num}{typ}"
        dots = num.count(".")
        if dots == 2:
            ref = resolve_ref(text, known) or text
            out.append(RefMention(text, "provision", ref, ref in full_refs))
        else:
            out.append(RefMention(text, "section" if dots == 1 else "chapter", f"{sb} {num}", False))
    return list(dict.fromkeys(out))
