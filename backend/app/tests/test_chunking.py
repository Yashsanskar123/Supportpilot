import pytest

from app.rag.chunking import chunk_document, count_tokens
from app.rag.parsing import parse_document

LONG = " ".join(f"Sentence number {i} explains policy detail." for i in range(80))


def _md(*sections: tuple[str, str]) -> bytes:
    return "\n\n".join(f"# {h}\n\n{b}" for h, b in sections).encode()


def test_chunks_respect_size_limit():
    chunks = chunk_document(parse_document("txt", LONG.encode()), chunk_size=100, overlap=15)
    assert len(chunks) > 3
    assert all(c.token_count <= 100 for c in chunks)


def test_chunks_split_on_sentence_boundaries():
    chunks = chunk_document(parse_document("txt", LONG.encode()), chunk_size=100, overlap=0)
    for c in chunks:
        assert c.text.rstrip().endswith("."), c.text[-30:]
        assert c.text.startswith("Sentence")


def test_overlap_repeats_trailing_sentences():
    chunks = chunk_document(parse_document("txt", LONG.encode()), chunk_size=100, overlap=20)
    first_tail = chunks[0].text.split(". ")[-1]
    assert first_tail.rstrip(".") in chunks[1].text


def test_zero_overlap_has_no_repeated_text():
    chunks = chunk_document(parse_document("txt", LONG.encode()), chunk_size=100, overlap=0)
    seen = set()
    for c in chunks:
        for s in c.text.split(". "):
            assert s not in seen
            seen.add(s)


def test_sections_stay_separate_and_carry_heading_metadata():
    data = _md(("Returns", "Return within 45 days. " * 5), ("Shipping", "Ships in 3-5 days. " * 5))
    chunks = chunk_document(parse_document("md", data), chunk_size=40, overlap=5)
    sections = {c.section for c in chunks}
    assert sections == {"Returns", "Shipping"}
    for c in chunks:
        if c.section == "Shipping":
            assert "45 days" not in c.text


def test_page_numbers_are_preserved():
    from app.tests.helpers import make_pdf

    p = parse_document("pdf", make_pdf(["Page one text.", "Page two text."]))
    chunks = chunk_document(p, chunk_size=200, overlap=0)
    assert chunks[0].page_number == 1


def test_oversized_sentence_is_split_by_words():
    giant = ("word " * 500).strip() + "."
    chunks = chunk_document(parse_document("txt", giant.encode()), chunk_size=100, overlap=10)
    assert all(c.token_count <= 100 for c in chunks)
    assert sum(c.token_count for c in chunks) >= 500


def test_defaults_are_700_and_100():
    text = " ".join(f"Sentence {i} has some words." for i in range(900))
    chunks = chunk_document(parse_document("txt", text.encode()))
    assert max(c.token_count for c in chunks) <= 700
    assert len(chunks) > 3


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1), (50, 80)])
def test_invalid_config_rejected(size, overlap):
    with pytest.raises(ValueError):
        chunk_document(parse_document("txt", b"Hello world."), chunk_size=size, overlap=overlap)


def test_chunk_indexes_are_sequential():
    chunks = chunk_document(parse_document("txt", LONG.encode()), chunk_size=80, overlap=10)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_count_tokens_is_deterministic():
    assert count_tokens("Hello, world!") == 4
