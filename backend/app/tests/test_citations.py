import uuid

from app.rag.citations import extract_citations, has_citation
from app.rag.types import RetrievedChunk


def _chunk(name, page=None, section=None, text="Some evidence text."):
    return RetrievedChunk(chunk_id=uuid.uuid4(), document_id=uuid.uuid4(), document_name=name, text=text,
                          page_number=page, section=section, token_count=4)


def test_citations_map_to_actual_retrieved_chunks():
    ev = [_chunk("a.pdf", page=3), _chunk("b.md", section="Returns")]
    text, cites, invalid = extract_citations("Returns take 45 days [2]. Shipping is free [1].", ev)
    assert [c.index for c in cites] == [1, 2]
    assert cites[0].document_name == "a.pdf" and cites[0].page_number == 3
    assert cites[1].chunk_id == str(ev[1].chunk_id) and cites[1].section == "Returns"
    assert invalid == [] and text.endswith("[1].")


def test_fabricated_markers_are_removed_and_reported():
    ev = [_chunk("a.pdf")]
    text, cites, invalid = extract_citations("Fact one [1]. Fact two [7].", ev)
    assert invalid == [7]
    assert "[7]" not in text
    assert [c.index for c in cites] == [1]


def test_only_fabricated_markers_yields_no_citations():
    _, cites, invalid = extract_citations("Made up [4].", [_chunk("a.pdf")])
    assert cites == [] and invalid == [4]


def test_comma_grouped_markers_are_expanded():
    ev = [_chunk("a.pdf"), _chunk("b.pdf")]
    text, cites, _ = extract_citations("Both agree [1, 2].", ev)
    assert [c.index for c in cites] == [1, 2] and "[1][2]" in text


def test_marker_zero_is_invalid():
    _, cites, invalid = extract_citations("Bad [0].", [_chunk("a.pdf")])
    assert cites == [] and invalid == [0]


def test_snippet_is_truncated():
    ev = [_chunk("a.pdf", text="word " * 200)]
    _, cites, _ = extract_citations("x [1]", ev)
    assert len(cites[0].snippet) <= 280


def test_has_citation():
    assert has_citation("yes [1]") and not has_citation("no markers")
