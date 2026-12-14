"""Document parsing: PDF, DOCX, TXT and Markdown -> structured blocks.

Each block keeps the page number (PDF) and the nearest heading (Markdown / DOCX) so that chunks can
carry useful citation metadata.
"""

from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from app.core.exceptions import IngestionError, ValidationFailed

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}


@dataclass
class Block:
    text: str
    page: int | None = None
    heading: str | None = None
    is_heading: bool = False


@dataclass
class ParsedDocument:
    blocks: list[Block]
    page_count: int | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(b.text for b in self.blocks)


# --------------------------------------------------------------------------- validation
def validate_upload(filename: str, content: bytes, max_bytes: int) -> str:
    """Validate extension, size and magic bytes. Returns the normalised extension (no dot)."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValidationFailed(
            f"Unsupported file type '{ext or 'none'}'. Allowed: PDF, DOCX, TXT, Markdown."
        )
    if not content:
        raise ValidationFailed("The uploaded file is empty.")
    if len(content) > max_bytes:
        raise ValidationFailed(f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit.")
    if ext == ".pdf" and not content.lstrip()[:5].startswith(b"%PDF-"):
        raise ValidationFailed("File content is not a valid PDF.")
    if ext == ".docx":
        if not content.startswith(b"PK"):
            raise ValidationFailed("File content is not a valid DOCX.")
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                if "word/document.xml" not in zf.namelist():
                    raise ValidationFailed("File content is not a valid DOCX.")
                # Basic zip-bomb guard.
                if sum(i.file_size for i in zf.infolist()) > 200 * 1024 * 1024:
                    raise ValidationFailed("DOCX expands to an unreasonable size.")
        except zipfile.BadZipFile as exc:
            raise ValidationFailed("File content is not a valid DOCX.") from exc
    if ext in {".txt", ".md", ".markdown"} and b"\x00" in content[:4096]:
        raise ValidationFailed("Text file appears to be binary.")
    return "md" if ext == ".markdown" else ext.lstrip(".")


def safe_filename(name: str) -> str:
    """Strip directories and unusual characters from a client-supplied filename."""
    base = Path(name.replace("\\", "/")).name
    base = unicodedata.normalize("NFKC", base)
    base = re.sub(r"[^\w.\- ()]", "_", base).strip(" .")
    return (base or "document")[:200]


# --------------------------------------------------------------------------- normalisation
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPACES = re.compile(r"[ \t ]+")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CTRL.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _SPACES.sub(" ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


# --------------------------------------------------------------------------- format parsers
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_BOLD_LINE = re.compile(r"^\*\*(.+?)\*\*:?$")
_BULLET = re.compile(r"^\s*(?:[-*\u2022\u25cf]|\d+[.)])\s+")
_HEADING_MAX_WORDS = 6
_HEADING_MAX_CHARS = 70


def _plain_heading(lines: list[str], i: int) -> str | None:
    """Detects a heading in text that has no Markdown markup (typical for .txt policy files).

    Deliberately conservative: a heading is a short, unpunctuated line that stands alone at the start of a
    paragraph and is directly followed by content. A wrong guess only moves a chunk boundary and a label.
    """
    line = lines[i].strip()
    if not line or _BULLET.match(line):
        return None
    bold = _BOLD_LINE.match(line)
    candidate = (bold.group(1) if bold else line).strip().rstrip(":").strip()
    if not candidate or len(candidate) > _HEADING_MAX_CHARS or len(candidate.split()) > _HEADING_MAX_WORDS:
        return None
    if not bold and candidate[-1] in ".,;!?":
        return None
    if not (candidate[0].isupper() or candidate[0].isdigit()):
        return None
    at_paragraph_start = i == 0 or not lines[i - 1].strip()
    following = lines[i + 1].strip() if i + 1 < len(lines) else ""
    # A next line that starts in lowercase is the continuation of a hard-wrapped sentence, not new content.
    if not following or following[0].islower():
        return None
    return candidate if at_paragraph_start else None


def _parse_plain(text: str, markdown: bool) -> ParsedDocument:
    text = normalize_text(text)
    blocks: list[Block] = []
    heading_stack: list[tuple[int, str]] = []
    current_heading: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            para = "\n".join(buffer).strip()
            if para:
                blocks.append(Block(para, heading=current_heading))
            buffer.clear()

    def open_heading(level: int, title: str) -> None:
        nonlocal heading_stack, current_heading
        flush()
        heading_stack = [h for h in heading_stack if h[0] < level] + [(level, title)]
        current_heading = " > ".join(h[1] for h in heading_stack)
        blocks.append(Block(title, heading=current_heading, is_heading=True))

    lines = text.split("\n")
    for i, line in enumerate(lines):
        m = _MD_HEADING.match(line) if markdown else None
        if m:
            open_heading(len(m.group(1)), m.group(2).strip())
            continue
        if not line.strip():
            flush()
            continue
        title = None if buffer else _plain_heading(lines, i)
        if title:
            # Plain-text headings are all one level; a Markdown "#" document keeps its own levels.
            open_heading(1, title)
        else:
            buffer.append(line)
    flush()
    return ParsedDocument(blocks=blocks)


def _decode(content: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16"):
        try:
            return content.decode(enc)
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1")


def _parse_docx(content: bytes) -> ParsedDocument:
    from docx import Document as DocxDocument

    try:
        doc = DocxDocument(io.BytesIO(content))
    except Exception as exc:
        raise IngestionError(f"Could not open DOCX: {exc}") from exc

    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []
    current: str | None = None

    # Iterate body in document order so tables stay next to their surrounding text.
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, doc)
            text = normalize_text(para.text)
            if not text:
                continue
            style = (para.style.name or "") if para.style is not None else ""
            m = re.match(r"Heading\s*(\d)", style, re.IGNORECASE)
            if m or style.lower() == "title":
                level = int(m.group(1)) if m else 1
                stack = [h for h in stack if h[0] < level] + [(level, text)]
                current = " > ".join(h[1] for h in stack)
                blocks.append(Block(text, heading=current, is_heading=True))
            else:
                blocks.append(Block(text, heading=current))
        elif tag == "tbl":
            table = Table(child, doc)
            rows = []
            for row in table.rows:
                cells = []
                for cell in row.cells:
                    t = normalize_text(cell.text).replace("\n", " ")
                    if not cells or cells[-1] != t:  # merged cells repeat their text
                        cells.append(t)
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                blocks.append(Block("\n".join(rows), heading=current))
    return ParsedDocument(blocks=blocks)


def _parse_pdf(content: bytes) -> ParsedDocument:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            try:
                if not reader.decrypt(""):
                    raise IngestionError("PDF is password protected.")
            except IngestionError:
                raise
            except Exception as exc:
                raise IngestionError("PDF is encrypted and cannot be read.") from exc
        pages = list(reader.pages)
    except IngestionError:
        raise
    except (PdfReadError, ValueError, KeyError) as exc:
        raise IngestionError(f"Could not read PDF: {exc}") from exc

    blocks: list[Block] = []
    warnings: list[str] = []
    empty_pages = 0
    for number, page in enumerate(pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception as exc:  # a single bad page should not fail the whole file
            warnings.append(f"Page {number}: text extraction failed ({exc.__class__.__name__}).")
            continue
        text = normalize_text(raw)
        if not text:
            empty_pages += 1
            continue
        for para in _paragraphs(text):
            blocks.append(Block(para, page=number))
    if empty_pages:
        warnings.append(
            f"{empty_pages} page(s) had no extractable text (scanned images are not OCR'd)."
        )
    return ParsedDocument(blocks=blocks, page_count=len(pages), warnings=warnings)


def parse_document(file_type: str, content: bytes) -> ParsedDocument:
    if file_type == "pdf":
        parsed = _parse_pdf(content)
    elif file_type == "docx":
        parsed = _parse_docx(content)
    elif file_type == "md":
        parsed = _parse_plain(_decode(content), markdown=True)
    elif file_type == "txt":
        parsed = _parse_plain(_decode(content), markdown=False)
    else:
        raise IngestionError(f"Unsupported file type: {file_type}")
    if not any(b.text.strip() and not b.is_heading for b in parsed.blocks):
        raise IngestionError("No extractable text found in the document.")
    return parsed
