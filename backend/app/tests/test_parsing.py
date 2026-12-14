import pytest

from app.core.exceptions import IngestionError, ValidationFailed
from app.rag.parsing import normalize_text, parse_document, safe_filename, validate_upload
from app.tests.helpers import make_docx, make_pdf

MB = 1024 * 1024


def test_markdown_headings_become_section_paths():
    p = parse_document("md", b"# Returns\n\nText A.\n\n## Refunds\n\nText B.\n")
    body = [b for b in p.blocks if not b.is_heading]
    assert body[0].heading == "Returns"
    assert body[1].heading == "Returns > Refunds"


def test_txt_paragraphs():
    p = parse_document("txt", b"First paragraph.\n\nSecond paragraph.")
    assert [b.text for b in p.blocks] == ["First paragraph.", "Second paragraph."]


def test_docx_headings_and_text():
    data = make_docx([("Heading 1", "Warranty"), ("Normal", "Two years."), ("Heading 2", "Claims"), ("Normal", "Use the form.")])
    p = parse_document("docx", data)
    body = [b for b in p.blocks if not b.is_heading]
    assert body[0].heading == "Warranty" and body[1].heading == "Warranty > Claims"


def test_pdf_text_with_page_numbers():
    p = parse_document("pdf", make_pdf(["Alpha page one.", "Beta page two."]))
    assert p.page_count == 2
    assert [(b.page, b.text) for b in p.blocks] == [(1, "Alpha page one."), (2, "Beta page two.")]


def test_empty_document_is_an_ingestion_error():
    with pytest.raises(IngestionError):
        parse_document("txt", b"   \n\n  ")


def test_corrupt_pdf_is_an_ingestion_error():
    with pytest.raises(IngestionError):
        parse_document("pdf", b"%PDF-1.4 this is not really a pdf")


@pytest.mark.parametrize(
    "name,content",
    [("a.exe", b"MZ"), ("a", b"x"), ("a.txt", b""), ("a.pdf", b"not a pdf"), ("a.docx", b"not a zip"), ("a.txt", b"abc\x00def")],
)
def test_validate_upload_rejects_bad_files(name, content):
    with pytest.raises(ValidationFailed):
        validate_upload(name, content, 15 * MB)


def test_validate_upload_size_limit():
    with pytest.raises(ValidationFailed):
        validate_upload("a.txt", b"x" * (2 * MB), 1 * MB)


def test_validate_upload_accepts_supported_types():
    assert validate_upload("a.markdown", b"# hi", MB) == "md"
    assert validate_upload("a.pdf", make_pdf(["x"]), MB) == "pdf"


def test_safe_filename_strips_paths():
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename("C:\\evil\\report.pdf") == "report.pdf"
    assert "/" not in safe_filename("a/b/c.txt")


def test_normalize_text_fixes_hyphenation_and_whitespace():
    assert normalize_text("ship-\nping   costs\r\n\r\n\r\n\r\nmore") == "shipping costs\n\nmore"
