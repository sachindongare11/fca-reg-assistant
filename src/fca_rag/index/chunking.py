"""Provision -> chunks. A chunk never spans two provisions.

Most provisions are one chunk. Long ones (tables, annexes) are split at paragraph breaks
into windows of at most `max_chars`, each still tagged with the provision's ref and titles,
so retrieval can aggregate back to the provision.
"""

from dataclasses import dataclass

from fca_rag.models import Provision

MAX_CHARS = 1500  # ~350 tokens, inside the embedder's 512-token window with the header


@dataclass(frozen=True)
class Chunk:
    ref: str
    idx: int
    content: str  # text shown to the LLM / user (keeps *glossary* markup)
    embed_text: str  # header + plain text, used for embeddings and BM25


def plain(text: str) -> str:
    return text.replace("*", "")


def header(p: Provision) -> str:
    return f"{p.ref} ({p.type_label}) | {p.sourcebook} {p.chapter} {p.chapter_title} > {p.section} {p.section_title}"


def _windows(paragraphs: list[str], max_chars: int) -> list[str]:
    out: list[str] = []
    cur = ""
    for para in paragraphs:
        while len(para) > max_chars:  # a single huge paragraph: hard split on a space
            cut = para.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            if cur:
                out.append(cur)
                cur = ""
            out.append(para[:cut].strip())
            para = para[cut:].strip()
        if cur and len(cur) + 1 + len(para) > max_chars:
            out.append(cur)
            cur = para
        else:
            cur = f"{cur}\n{para}" if cur else para
    if cur:
        out.append(cur)
    return out


def chunk_provision(p: Provision, max_chars: int = MAX_CHARS) -> list[Chunk]:
    paragraphs = [line for line in p.text.split("\n") if line.strip()] or [p.text]
    head = header(p)
    return [
        Chunk(ref=p.ref, idx=i, content=w, embed_text=f"{head}\n{plain(w)}")
        for i, w in enumerate(_windows(paragraphs, max_chars))
    ]
