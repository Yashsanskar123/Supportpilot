"""HTTP-level tests: auth, uploads, chat, escalation workflow, settings, dashboard numbers."""

import io

from sqlalchemy import func, select

from app.db.models import Chunk, Document
from app.providers.llm import set_llm
from app.tests.helpers import POLICY_MD, answer, classification, make_docx, make_pdf, scripted_llm


def upload(client, headers, name="policy.md", content=POLICY_MD):
    return client.post("/api/documents", files={"file": (name, io.BytesIO(content))}, headers=headers)


# ----------------------------------------------------------------------------- auth
def test_health_reports_database_and_pgvector(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["pgvector"] is True


def test_admin_routes_require_authentication(client):
    for method, path in [("get", "/api/documents"), ("get", "/api/conversations"), ("get", "/api/settings"),
                         ("get", "/api/overview"), ("get", "/api/escalations"), ("get", "/api/evaluation/runs")]:
        assert getattr(client, method)(path).status_code == 401, path
    assert client.get("/api/documents", headers={"Authorization": "Bearer garbage"}).status_code == 401


def test_login_success_and_failures(client, admin_headers):
    assert client.get("/api/auth/me", headers=admin_headers).json()["email"] == "admin@test.local"
    bad = client.post("/api/auth/login", json={"email": "admin@test.local", "password": "wrong-password"})
    unknown = client.post("/api/auth/login", json={"email": "nobody@test.local", "password": "wrong-password"})
    assert bad.status_code == unknown.status_code == 401 and bad.json()["error"]["message"] == unknown.json()["error"]["message"]


def test_password_is_stored_hashed(client, admin_headers, db):
    from app.db.models import User

    assert db.scalar(select(User.password_hash)).startswith("$2")


def test_login_rate_limit(client, monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "rate_limit_login_per_minute", 3)
    codes = [client.post("/api/auth/login", json={"email": "a@b.c", "password": "x"}).status_code for _ in range(5)]
    assert codes[:3] == [401] * 3 and codes[3:] == [429, 429]


# ----------------------------------------------------------------------------- documents
def test_upload_indexes_document_and_tracks_status(client, admin_headers):
    r = upload(client, admin_headers)
    assert r.status_code == 202
    doc = client.get(f"/api/documents/{r.json()['id']}", headers=admin_headers).json()
    assert doc["status"] == "indexed" and doc["chunk_count"] > 0 and doc["error_message"] is None
    assert [e["step"] for e in doc["ingestion_log"]][:2] == ["start", "parse"]
    assert client.get(f"/api/documents/{doc['id']}/chunks", headers=admin_headers).json()[0]["section"]


def test_upload_pdf_and_docx(client, admin_headers):
    assert upload(client, admin_headers, "a.pdf", make_pdf(["Warranty lasts two years."])).status_code == 202
    assert upload(client, admin_headers, "b.docx", make_docx([("Heading 1", "Care"), ("Normal", "Dry the tent fully.")])).status_code == 202
    docs = client.get("/api/documents", headers=admin_headers).json()
    assert {d["status"] for d in docs} == {"indexed"} and {d["file_type"] for d in docs} == {"pdf", "docx"}


def test_unreadable_file_is_marked_failed_with_error(client, admin_headers):
    r = upload(client, admin_headers, "empty.txt", b"   \n  ")
    doc = client.get(f"/api/documents/{r.json()['id']}", headers=admin_headers).json()
    assert doc["status"] == "failed" and "No extractable text" in doc["error_message"]
    assert client.get(f"/api/documents?status=failed", headers=admin_headers).json()[0]["id"] == doc["id"]


def test_upload_validation(client, admin_headers):
    assert upload(client, admin_headers, "virus.exe", b"MZ").status_code == 422
    assert upload(client, admin_headers, "fake.pdf", b"not a pdf").status_code == 422
    assert upload(client, admin_headers, "x.txt", b"").status_code == 422
    assert upload(client, admin_headers, "../../evil.md", b"# ok\n\nSome text here.").json()["filename"] == "evil.md"


def test_upload_size_limit(client, admin_headers, monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "max_upload_mb", 1)
    assert upload(client, admin_headers, "big.txt", b"a" * (1024 * 1024 + 10)).status_code == 422


def test_duplicate_upload_is_rejected(client, admin_headers):
    assert upload(client, admin_headers).status_code == 202
    assert upload(client, admin_headers, "copy.md").status_code == 409


def test_search_filter_and_delete(client, admin_headers, db):
    doc_id = upload(client, admin_headers).json()["id"]
    upload(client, admin_headers, "other.txt", b"Gift cards cannot be returned.")
    assert [d["filename"] for d in client.get("/api/documents?q=poli", headers=admin_headers).json()] == ["policy.md"]
    assert client.get("/api/documents?q=%25", headers=admin_headers).json() == []  # wildcard is escaped
    assert client.delete(f"/api/documents/{doc_id}", headers=admin_headers).status_code == 204
    assert client.get(f"/api/documents/{doc_id}", headers=admin_headers).status_code == 404
    assert db.scalar(select(func.count()).select_from(Chunk).where(Chunk.document_id == doc_id)) == 0


def test_knowledge_base_search_endpoint(client, admin_headers):
    upload(client, admin_headers)
    r = client.post("/api/knowledge-base/search", json={"query": "how long does standard shipping take"}, headers=admin_headers).json()
    assert r["results"][0]["document_name"] == "policy.md" and "diagnostics" in r


# ----------------------------------------------------------------------------- chat
def _start(client):
    return client.post("/api/chat/conversations", json={"customer_id": "cust-42"}).json()["id"]


def test_grounded_chat_returns_citations_and_persists(client, admin_headers):
    upload(client, admin_headers)
    set_llm(scripted_llm(classification("question", "standard shipping time"), answer("Standard shipping takes 3-5 business days [1].")))
    cid = _start(client)
    r = client.post(f"/api/chat/conversations/{cid}/messages", json={"content": "How long does shipping take?"}).json()
    msg = r["assistant_message"]
    assert r["response_type"] == "answer" and msg["citations"][0]["document_name"] == "policy.md"
    assert "meta" not in msg  # internal diagnostics are not exposed to customers
    history = client.get(f"/api/chat/conversations/{cid}").json()
    assert [m["role"] for m in history["messages"]] == ["customer", "assistant"]
    # source preview works for cited chunks only
    ok = client.get(f"/api/chat/conversations/{cid}/citations/{msg['citations'][0]['chunk_id']}")
    assert ok.status_code == 200 and "3-5 business days" in ok.json()["text"]
    assert client.get(f"/api/chat/conversations/{cid}/citations/{'0' * 8}-0000-0000-0000-{'0' * 12}").status_code == 404


def test_chat_input_validation(client):
    cid = _start(client)
    assert client.post(f"/api/chat/conversations/{cid}/messages", json={"content": ""}).status_code == 422
    assert client.post(f"/api/chat/conversations/{cid}/messages", json={"content": "   "}).status_code == 422
    assert client.post(f"/api/chat/conversations/{cid}/messages", json={"content": "x" * 2001}).status_code == 422
    assert client.post("/api/chat/conversations/not-a-uuid/messages", json={"content": "hi"}).status_code == 422
    missing = client.post("/api/chat/conversations/00000000-0000-0000-0000-000000000000/messages", json={"content": "hi"})
    assert missing.status_code == 404


def test_provider_failure_returns_503_and_keeps_customer_message(client, admin_headers, monkeypatch):
    from app.core.exceptions import ProviderError
    from app.providers.llm import MockLLM

    upload(client, admin_headers)

    def boom(messages, json_mode):
        raise ProviderError("Groq rejected the API key (401).")

    set_llm(MockLLM(handler=boom))
    cid = _start(client)
    r = client.post(f"/api/chat/conversations/{cid}/messages", json={"content": "How long does shipping take?"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "provider_unavailable"
    assert [m["role"] for m in client.get(f"/api/chat/conversations/{cid}").json()["messages"]] == ["customer"]


def test_missing_groq_key_gives_clear_error(client, admin_headers, monkeypatch):
    from app.core.config import get_settings

    upload(client, admin_headers)
    monkeypatch.setattr(get_settings(), "llm_provider", "groq")
    monkeypatch.setattr(get_settings(), "groq_api_key", "")
    cid = _start(client)
    r = client.post(f"/api/chat/conversations/{cid}/messages", json={"content": "How long does shipping take?"})
    assert r.status_code == 503 and "GROQ_API_KEY" in r.json()["error"]["message"]


def test_chat_rate_limit(client, monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "rate_limit_chat_per_minute", 2)
    codes = [client.post("/api/chat/conversations", json={}).status_code for _ in range(4)]
    assert codes == [201, 201, 429, 429]


# ----------------------------------------------------------------------------- escalation workflow
def test_full_escalation_workflow(client, admin_headers):
    set_llm(scripted_llm())  # human requests never call the LLM
    cid = _start(client)
    r = client.post(f"/api/chat/conversations/{cid}/messages", json={"content": "Please let me speak to a human"}).json()
    assert r["escalated"] and r["status"] == "escalated" and r["response_type"] == "escalation"

    escs = client.get("/api/escalations?status=pending", headers=admin_headers).json()
    assert len(escs) == 1 and escs[0]["reason_code"] == "human_request"
    detail = client.get(f"/api/escalations/{escs[0]['id']}", headers=admin_headers).json()
    assert detail["customer_id"] == "cust-42" and detail["history_snapshot"][0]["content"].startswith("Please let me")

    # while a human owns the conversation the bot stays silent
    again = client.post(f"/api/chat/conversations/{cid}/messages", json={"content": "Hello? Anyone there?"}).json()
    assert again["assistant_message"] is None and again["response_type"] == "awaiting_human"

    reply = client.post(f"/api/escalations/{escs[0]['id']}/reply", json={"content": "Hi, this is Sam. How can I help?"}, headers=admin_headers)
    assert reply.status_code == 201
    assert client.get(f"/api/escalations/{escs[0]['id']}", headers=admin_headers).json()["status"] == "in_review"
    roles = [m["role"] for m in client.get(f"/api/chat/conversations/{cid}").json()["messages"]]
    assert roles == ["customer", "assistant", "customer", "agent"]

    done = client.post(f"/api/escalations/{escs[0]['id']}/resolve", json={"note": "Refund issued"}, headers=admin_headers).json()
    assert done["status"] == "resolved" and done["resolution_note"] == "Refund issued"
    assert client.get(f"/api/conversations/{cid}", headers=admin_headers).json()["status"] == "resolved"
    assert client.post(f"/api/escalations/{escs[0]['id']}/reply", json={"content": "late"}, headers=admin_headers).status_code == 409


def test_no_answer_offers_escalation_then_accepting_creates_record(client, admin_headers):
    set_llm(scripted_llm(classification("question", "do you sell kayaks")))
    cid = _start(client)
    first = client.post(f"/api/chat/conversations/{cid}/messages", json={"content": "Do you sell kayaks?"}).json()
    assert first["response_type"] == "no_answer" and not first["escalated"]
    assert client.get("/api/conversations?unanswered=true", headers=admin_headers).json()["total"] == 1
    second = client.post(f"/api/chat/conversations/{cid}/messages", json={"content": "yes please"}).json()
    assert second["escalated"] and client.get("/api/escalations", headers=admin_headers).json()[0]["reason_code"] == "human_request"


def test_closed_conversation_rejects_messages(client):
    cid = _start(client)
    client.post(f"/api/chat/conversations/{cid}/close")
    assert client.post(f"/api/chat/conversations/{cid}/messages", json={"content": "hi"}).status_code == 409


# ----------------------------------------------------------------------------- settings & overview
def test_settings_roundtrip_and_validation(client, admin_headers):
    s = client.get("/api/settings", headers=admin_headers).json()
    s.update(assistant_name="Penny", business_name="Northwind", escalation_keywords=["wholesale", " Wholesale ", ""])
    s["retrieval"]["final_context_size"] = 3
    out = client.put("/api/settings", json=s, headers=admin_headers).json()
    assert out["assistant_name"] == "Penny" and out["escalation_keywords"] == ["wholesale"] and out["retrieval"]["final_context_size"] == 3
    assert client.get("/api/chat/config").json()["assistant_name"] == "Penny"
    for bad in ({"assistant_name": ""}, {"retrieval": {**s["retrieval"], "final_context_size": 0}}, {"retrieval": {**s["retrieval"], "similarity_threshold": 1.5}}, {"max_failed_attempts": 0}):
        assert client.put("/api/settings", json={**s, **bad}, headers=admin_headers).status_code == 422


def test_overview_numbers_come_from_the_database(client, admin_headers):
    empty = client.get("/api/overview", headers=admin_headers).json()
    assert empty["conversations"]["total"] == 0 and empty["documents"]["indexed"] == 0 and empty["recent_activity"] == []
    upload(client, admin_headers)
    set_llm(scripted_llm())
    for _ in range(2):
        _start(client)
    cid = _start(client)
    client.post(f"/api/chat/conversations/{cid}/messages", json={"content": "talk to a human"})
    o = client.get("/api/overview", headers=admin_headers).json()
    assert o["conversations"]["total"] == 3 and o["conversations"]["open"] == 2 and o["conversations"]["escalated"] == 1
    assert o["documents"]["indexed"] == 1 and o["escalations"]["pending"] == 1 and len(o["recent_activity"]) >= 3


# ------------------------------------------------------------- citations through the real HTTP layer
def test_citations_with_highlights_survive_reload_and_reach_the_admin_view(client, admin_headers):
    from app.tests.helpers import ACME_POLICY, claims_answer, dynamic_llm

    r = client.post("/api/documents", headers=admin_headers, files={"file": ("acme.txt", io.BytesIO(ACME_POLICY), "text/plain")})
    assert r.status_code in (200, 201, 202), r.text
    q = "Are electronic products covered by warranty?"
    gap = "Our documents do not specify whether accidental damage is repaired. Would you like me to connect you with human support?"

    def build(ids, prompt, attempt):
        w = ids["Warranty policy"]
        return claims_answer([("Yes, electronic products have a 1-year manufacturer warranty.", [w]),
                              ("Physical damage and liquid damage are not covered.", [w])], gap=gap)

    set_llm(dynamic_llm(classification("question", q), build))
    cid = _start(client)
    sent = client.post(f"/api/chat/conversations/{cid}/messages", json={"content": q}).json()
    assert sent["response_type"] == "answer"
    cit = sent["assistant_message"]["citations"]
    assert [c["index"] for c in cit] == [1] and cit[0]["section"] == "Warranty policy"
    assert cit[0]["highlights"] == ["Electronic products have a 1-year manufacturer warranty.", "Physical damage and liquid damage are not covered."]
    assert "**" not in sent["assistant_message"]["content"]

    # a page refresh = a new GET: citations come from the database, not from client state
    again = client.get(f"/api/chat/conversations/{cid}").json()
    assert again["messages"][1]["citations"] == cit and again["status"] == "open"
    preview = client.get(f"/api/chat/conversations/{cid}/citations/{cit[0]['chunk_id']}").json()
    assert preview["section"] == "Warranty policy" and "Physical damage and liquid damage" in preview["text"]

    # the admin sees the per-claim validation that produced the answer
    admin = client.get(f"/api/conversations/{cid}", headers=admin_headers).json()
    claims = admin["messages"][1]["meta"]["validation"]["checks"]["claims"]
    assert [c["passed"] for c in claims] == [True, True] and claims[0]["supporting_sentence"].startswith("Electronic products")


def test_unsupported_question_returns_no_citations(client, admin_headers):
    client.post("/api/documents", headers=admin_headers, files={"file": ("p.md", io.BytesIO(POLICY_MD), "text/markdown")})
    set_llm(scripted_llm(classification("question", "student discount")))
    cid = _start(client)
    r = client.post(f"/api/chat/conversations/{cid}/messages", json={"content": "Do students get a discount?"}).json()
    assert r["response_type"] == "no_answer" and r["assistant_message"]["citations"] == []
