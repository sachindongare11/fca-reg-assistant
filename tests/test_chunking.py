from fca_rag.index.chunking import MAX_CHARS, chunk_provision, header, plain
from fca_rag.models import Provision


def prov(text: str, ref: str = "SYSC 6.1.1R") -> Provision:
    return Provision(
        ref=ref, sourcebook="SYSC", chapter="6", section="6.1", number="6.1.1", type="R",
        chapter_title="Compliance", section_title="General", text=text,
        source="synthetic", source_file="t", synthetic=True,
    )


def test_short_provision_is_one_chunk_with_header():
    [c] = chunk_provision(prov("A *firm* must comply."))
    assert c.ref == "SYSC 6.1.1R" and c.idx == 0
    assert c.content == "A *firm* must comply."
    assert c.embed_text == "SYSC 6.1.1R (rule) | SYSC 6 Compliance > 6.1 General\nA firm must comply."


def test_long_provision_splits_on_paragraphs_within_provision():
    paras = [f"({i}) " + ("word " * 60).strip() for i in range(1, 15)]  # ~300 chars each
    chunks = chunk_provision(prov("\n".join(paras)))
    assert len(chunks) > 1
    assert all(c.ref == "SYSC 6.1.1R" for c in chunks)
    assert [c.idx for c in chunks] == list(range(len(chunks)))
    assert all(len(c.content) <= MAX_CHARS for c in chunks)
    # Nothing lost or duplicated, and paragraphs are not cut mid-way.
    assert "\n".join(c.content for c in chunks).split("\n") == [p.strip() for p in paras]


def test_every_chunk_carries_provision_header():
    chunks = chunk_provision(prov("\n".join(["x " * 400] * 3)))
    head = header(prov(""))
    assert all(c.embed_text.startswith(head + "\n") for c in chunks)


def test_single_oversized_paragraph_is_hard_split():
    text = "word " * 1000  # one paragraph, ~5000 chars
    chunks = chunk_provision(prov(text))
    assert len(chunks) >= 4 and all(len(c.content) <= MAX_CHARS for c in chunks)
    assert " ".join(c.content for c in chunks).split() == text.split()


def test_chunks_never_mix_provisions():
    a, b = prov("alpha " * 500, "SYSC 6.1.1R"), prov("beta " * 500, "SYSC 6.1.2R")
    for c in chunk_provision(a):
        assert "beta" not in c.content
    for c in chunk_provision(b):
        assert "alpha" not in c.content


def test_plain_strips_glossary_markup():
    assert plain("a *firm*'s *client*") == "a firm's client"
