"""Sentence splitting and citation checks (no LLM involved).

Status of each sentence after the structural check:
  cited        all citations resolve to provisions in the retrieved context (judge next)
  bad_citation at least one citation is not in the retrieved context
  uncited      a factual sentence with no citation
  meta         allowed without citation: a heading/lead-in line, or the fixed
               "The loaded Handbook sections do not address ..." gap statement

List items depend on their lead-in ("A firm must not:" / "- request warranties ..."): each
item carries the lead-in as context for the judge. Within a list block (lead-in plus its
items), a sentence with no citation of its own inherits the block's citations: the
lead-in's if it has any, otherwise those on the last item when that item is cited (models
often cite a whole list once, at its end).
"""

import re
from dataclasses import dataclass, field

NOT_COVERED_TOKEN = "NOT_COVERED"
GAP_PREFIX = "the loaded handbook sections do not address"

# [SYSC 6.1.1R], [COBS 4.2.1R; COBS 4.2.4G], [PRIN 2.1.1R, SYSC 4.1.1R]
# Any case; must contain a digit so "[see note]" or "[a]" are not taken as citations.
CITATION_RE = re.compile(r"\[([A-Za-z]{2,8}\s+[^\[\]]*?\d[^\[\]]{0,40}?)\]")
_ABBREV = r"(?<!\be\.g)(?<!\bi\.e)(?<!\betc)(?<!\bart)(?<!\bno)(?<!\bpara)(?<!\bp)"
# A sentence ends at . ! ? (optionally followed by a closing quote and citations) and
# whitespace, before a capital, a bracket, a quote, a digit or a list marker.
_SENT_END_RE = re.compile(rf"{_ABBREV}([.!?])([”\"’']?)((?:\s*\[[^\[\]]+\])*)\s+(?=[A-Z(\[\"'“‘0-9•\-*])", re.I)
CITATION_ONLY_RE = re.compile(r"(?:\s*\[[^\[\]]+\])+\s*[.]?")
_BARE_YES_NO_RE = re.compile(r"(?:[-*•]\s+)?(?:yes|no)[.,;]?", re.I)
_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*•]|\(?\d+[.)]|\(?[a-z][.)])\s+")


@dataclass
class Sentence:
    id: int
    text: str
    citations: list[str] = field(default_factory=list)
    status: str = ""
    verdict: str = ""  # judge: supported | partial | unsupported
    reason: str = ""
    line: int = 0  # source line, to rebuild paragraphs/bullets
    list_item: bool = False
    context: str = ""  # lead-in sentence for a list item, shown to the judge
    inherited: bool = False  # citations taken from the lead-in

    @property
    def kept(self) -> bool:
        return self.status == "meta" or (self.status == "cited" and self.verdict in ("supported", "partial"))


def split_sentences(answer: str) -> list[Sentence]:
    out: list[Sentence] = []
    for line_no, line in enumerate(answer.splitlines()):
        line = line.strip()
        if not line:
            continue
        pieces, start = [], 0
        for m in _SENT_END_RE.finditer(line):
            if _inside_quote(line[: m.end(2)]):
                continue  # a full stop inside quoted wording does not end the sentence
            pieces.append(line[start : m.end()].strip())
            start = m.end()
        pieces.append(line[start:].strip())
        merged: list[str] = []
        for p in pieces:
            # "Claim. [SYSC 6.1.1R]" can split before the citation; reattach it.
            if merged and CITATION_ONLY_RE.fullmatch(p):
                merged[-1] = f"{merged[-1]} {p}"
            # A bare "Yes." / "No." is judged together with the sentence that justifies it.
            elif merged and _BARE_YES_NO_RE.fullmatch(merged[-1]):
                merged[-1] = f"{merged[-1]} {p}"
            elif p:
                merged.append(p)
        is_item = bool(_LIST_MARKER_RE.match(line))
        for i, p in enumerate(merged):
            out.append(Sentence(id=len(out) + 1, text=p, line=line_no, list_item=is_item and i == 0))
    return out


def _inside_quote(prefix: str) -> bool:
    return prefix.count("“") > prefix.count("”") or prefix.count('"') % 2 == 1


def extract_citations(text: str) -> list[str]:
    refs: list[str] = []
    for m in CITATION_RE.finditer(text):
        for part in re.split(r"[;,]", m[1]):
            ref = " ".join(part.split())
            if ref and ref not in refs:
                refs.append(ref)
    return refs


def _is_lead_in(text: str) -> bool:
    return CITATION_RE.sub("", text).strip().rstrip(".").endswith(":")


def _is_meta(text: str) -> bool:
    plain = _LIST_MARKER_RE.sub("", text).strip()
    if plain.lower().startswith(GAP_PREFIX):
        return True
    return plain.endswith(":") and len(plain) <= 120  # lead-in to a list


def check_citations(sentences: list[Sentence], context_refs: set[str]) -> list[Sentence]:
    """Set structural status on each sentence. Matching is case- and space-insensitive."""
    canon = {" ".join(r.split()).upper(): r for r in context_refs}
    for s in sentences:
        found = extract_citations(s.text)
        resolved = [canon.get(" ".join(c.split()).upper()) for c in found]
        s.citations = [r or c for r, c in zip(resolved, found)]
        if not found:
            s.status = "meta" if _is_meta(s.text) else "uncited"
        elif any(r is None for r in resolved):
            s.status = "bad_citation"
            missing = [c for r, c in zip(resolved, found) if r is None]
            s.reason = f"cited but not in retrieved context: {', '.join(missing)}"
        else:
            s.status = "cited"

    for lead_in, items in _list_blocks(sentences):
        for it in items:
            it.context = lead_in.text if lead_in else ""
        if lead_in is not None and lead_in.status == "cited":
            source = lead_in
        elif items[-1].status == "cited":  # one citation at the end covering the whole list
            source = items[-1]
        else:
            continue
        for x in ([lead_in] if lead_in else []) + items:
            if x.status == "uncited":
                x.citations, x.status, x.inherited = list(source.citations), "cited", True
    return sentences


def _list_blocks(sentences: list[Sentence]) -> list[tuple[Sentence | None, list[Sentence]]]:
    """Group list items with the lead-in (a sentence ending in ':') that introduces them.

    Items on consecutive list lines belong to one block; a non-list sentence ends it.
    """
    blocks: list[tuple[Sentence | None, list[Sentence]]] = []
    lead_in: Sentence | None = None
    items: list[Sentence] = []
    for s in sentences:
        on_item_line = s.list_item or (items and s.line == items[-1].line)
        if on_item_line and (lead_in is not None or items):
            items.append(s)
            continue
        if lead_in is not None or items:
            blocks.append((lead_in, items))
        lead_in, items = (s, []) if (not s.list_item and _is_lead_in(s.text)) else (None, [s] if s.list_item else [])
    if lead_in is not None or items:
        blocks.append((lead_in, items))
    return [(li, its) for li, its in blocks if its]


def is_not_covered(answer: str) -> bool:
    text = answer.strip().strip(".").strip()
    return text == NOT_COVERED_TOKEN or text.upper().startswith(NOT_COVERED_TOKEN)


def rebuild(sentences: list[Sentence]) -> str:
    """Join kept sentences, preserving the original line breaks."""
    lines: dict[int, list[str]] = {}
    for s in sentences:
        if s.kept:
            lines.setdefault(s.line, []).append(s.text)
    return "\n".join(" ".join(parts) for _, parts in sorted(lines.items()))
