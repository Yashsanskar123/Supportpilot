from __future__ import annotations

import io
import json

from app.db.models import Document
from app.providers.embeddings import HashEmbedder
from app.providers.llm import LLMMessage, MockLLM
from app.services.document_service import create_document
from app.services.ingestion_service import ingest_document

POLICY_MD = b"""# Returns
Unused items can be returned within 45 days of delivery for a full refund.

# Shipping
Standard shipping takes 3-5 business days. Orders over $75 ship free.
Express shipping takes 1-2 business days and costs $14.99.

# Warranty
Tents carry a 2-year limited warranty against manufacturing defects.
"""


def add_document(db, name: str = "policy.md", content: bytes = POLICY_MD, chunk_size: int = 60):
    doc = create_document(db, name, content)
    ingest_document(db, doc.id, HashEmbedder(384), chunk_size=chunk_size, overlap=5)
    db.refresh(doc)
    return doc


def classification(intent="question", query=None, clarifying=None) -> dict:
    return {"intent": intent, "standalone_query": query or "", "clarifying_question": clarifying, "reason": "test"}


def answer(text: str, can_answer=True, clarify=False, question=None, sources=(1,)) -> dict:
    return {"can_answer": can_answer, "needs_clarification": clarify, "clarifying_question": question,
            "answer": text, "used_sources": list(sources)}


def scripted_llm(cls: dict | None = None, ans: dict | None = None, verify: dict | None = None) -> MockLLM:
    """Routes by the system prompt so tests do not depend on call order."""

    def handler(messages: list[LLMMessage], json_mode: bool) -> str:
        system = messages[0].content
        if "routing component" in system:
            if cls is None:
                raise AssertionError("classifier called unexpectedly")
            return json.dumps(cls)
        if "customer support assistant" in system:
            if ans is None:
                raise AssertionError("answer generation called unexpectedly")
            return json.dumps(ans)
        if "strict fact-checker" in system:
            if verify is None:
                raise AssertionError("claim verifier called unexpectedly")
            return json.dumps(verify)
        raise AssertionError("unknown prompt")

    return MockLLM(handler=handler)


def claims_answer(claims: list[tuple], gap: str | None = None, **flags) -> dict:
    """Structured draft. Each claim is (text, [sources]) or (text, [sources], basis)."""
    return {
        "can_answer": flags.get("can_answer", True), "needs_clarification": False, "clarifying_question": None,
        "claims": [{"text": c[0], "sources": list(c[1]), "basis": c[2] if len(c) > 2 else "stated"} for c in claims],
        "not_specified": gap,
    }


def evidence_ids(messages: list[LLMMessage]) -> dict[str, int]:
    """Maps each evidence block's section label to its [n] number, read from the generation prompt."""
    import re

    user = messages[-1].content
    return {m.group(2): int(m.group(1)) for m in re.finditer(r'<evidence id="(\d+)"[^>]*section="([^"]*)"', user)}


def dynamic_llm(cls: dict, build, verify=None) -> MockLLM:
    """Like ``scripted_llm`` but ``build(ids, user_prompt, attempt)`` can choose evidence numbers by section label.

    ``build`` may return a different draft on later attempts (to test regeneration).
    """
    state = {"attempt": 0}

    def handler(messages: list[LLMMessage], json_mode: bool) -> str:
        system = messages[0].content
        if "routing component" in system:
            return json.dumps(cls)
        if "customer support assistant" in system:
            state["attempt"] += 1
            return json.dumps(build(evidence_ids(messages), messages[-1].content, state["attempt"]))
        if "strict fact-checker" in system:
            if verify is None:
                raise AssertionError("claim verifier called unexpectedly")
            return json.dumps(verify(messages[-1].content) if callable(verify) else verify)
        raise AssertionError("unknown prompt")

    return MockLLM(handler=handler)


ACME_POLICY = (
    "Return policy\n- Customers can return products within 30 days of delivery.\n"
    "- Products must be unused and in original packaging.\n"
    "- Refunds are processed within 5\u20137 business days after inspection.\n\n"
    "Shipping policy\n- Standard shipping: 3\u20135 business days.\n- Express shipping: 1\u20132 business days.\n"
    "- Orders above \u20b9999 qualify for free standard shipping.\n\n"
    "Warranty policy\n- Electronic products have a 1-year manufacturer warranty.\n"
    "- Physical damage and liquid damage are not covered.\n\n"
    "Customer support\n- Monday to Saturday, 9 AM to 6 PM.\n- Customers can request human support.\n"
).encode("utf-8")


def make_docx(paragraphs: list[tuple[str, str]]) -> bytes:
    from docx import Document as Docx

    d = Docx()
    for style, text in paragraphs:
        if style.startswith("Heading"):
            d.add_heading(text, level=int(style[-1]))
        else:
            d.add_paragraph(text)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def make_pdf(pages: list[str]) -> bytes:
    """Builds a minimal valid text PDF (one text line per page) without extra dependencies."""
    objs: list[bytes] = []
    n = len(pages)
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{3 + i * 2} 0 R" for i in range(n))
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    font_id = 3 + n * 2
    for i, text in enumerate(pages):
        content_id = 4 + i * 2
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode()
        )
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode()
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return bytes(out)
