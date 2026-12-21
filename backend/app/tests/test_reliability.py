"""Reliability fixes: evaluation scoping, interrupted indexing, live-chat rate limits."""

import pytest

from app.core.exceptions import RateLimitError
from app.db.models import Document, DocumentStatus
from app.evaluation.dataset import EvalDataset
from app.evaluation.runner import run_evaluation
from app.providers.embeddings import HashEmbedder
from app.providers.llm import MockLLM, set_llm
from app.rag.hybrid_search import HybridRetriever
from app.services import conversation_service as cs
from app.services.document_service import create_document
from app.services.ingestion_service import recover_interrupted_documents
from app.tests.helpers import add_document, classification, scripted_llm

OTHER_COMPANY = b"# Returns\nUnused items can be returned within 30 days of delivery for store credit only.\n"


# ----------------------------------------------------------------------------- evaluation scoping
def test_retriever_can_be_scoped_to_given_documents(db):
    mine = add_document(db, "policy.md")
    other = add_document(db, "other-company.md", OTHER_COMPANY)
    retriever_all = HybridRetriever(db, HashEmbedder(384))
    names_all = {c.document_name for c in retriever_all.retrieve("how many days to return unused items").chunks}
    assert names_all == {"policy.md", "other-company.md"}  # unscoped search sees both (the bug evaluation had)

    scoped = HybridRetriever(db, HashEmbedder(384), document_ids=[mine.id])
    names = {c.document_name for c in scoped.retrieve("how many days to return unused items").chunks}
    assert names == {"policy.md"}
    assert HybridRetriever(db, HashEmbedder(384), document_ids=[]).retrieve("return days").chunks == []
    assert other.id not in {c.document_id for c in scoped.retrieve("return").chunks}


def test_evaluation_ignores_documents_outside_the_dataset(db):
    add_document(db, "policy.md")
    add_document(db, "other-company.md", OTHER_COMPANY)
    ds = EvalDataset.model_validate({
        "name": "scoped", "documents": ["policy.md"],
        "cases": [{"id": "ret", "question": "How many days to return unused items?", "expected_behavior": "answer",
                   "expected_facts": [["45 days"]], "expected_documents": ["policy.md"]}],
    })
    report = run_evaluation(db, ds, with_generation=False)
    docs = {r["document"] for r in report["results"][0]["retrieved"]}
    assert docs == {"policy.md"}
    assert report["results"][0]["precision_at_k"] == 1.0


# ----------------------------------------------------------------------------- interrupted indexing
def test_interrupted_documents_are_marked_failed_on_startup(db):
    done = add_document(db, "done.md")
    stuck = create_document(db, "stuck.md", OTHER_COMPANY)
    queued = create_document(db, "queued.md", OTHER_COMPANY + b"Gift cards are not refundable.\n")
    stuck.status, queued.status = DocumentStatus.PROCESSING.value, DocumentStatus.UPLOADED.value
    db.commit()

    assert recover_interrupted_documents(db) == 2
    db.expire_all()
    assert db.get(Document, done.id).status == DocumentStatus.INDEXED.value
    for doc_id in (stuck.id, queued.id):
        doc = db.get(Document, doc_id)
        assert doc.status == DocumentStatus.FAILED.value and "Re-index" in doc.error_message
    assert recover_interrupted_documents(db) == 0  # nothing left to recover


# ----------------------------------------------------------------------------- live chat and provider limits
def test_chat_shows_a_friendly_message_and_keeps_the_customer_message(db):
    def handler(messages, json_mode):
        raise RateLimitError("Groq rate limit reached (429). Try again shortly.", retry_after=1)

    set_llm(MockLLM(handler=handler))
    conv = cs.create_conversation(db)
    with pytest.raises(RateLimitError) as exc:
        cs.send_customer_message(db, conv.id, "How long does shipping take?")
    assert "very busy" in exc.value.message and "Groq" not in exc.value.message
    assert not exc.value.daily_limit
    db.expire_all()
    assert [m.role for m in cs.get_conversation(db, conv.id).messages] == ["customer"]  # kept, so a retry reuses it


def test_chat_daily_quota_message(db):
    def handler(messages, json_mode):
        raise RateLimitError("daily", daily_limit=True)

    set_llm(MockLLM(handler=handler))
    conv = cs.create_conversation(db)
    with pytest.raises(RateLimitError) as exc:
        cs.send_customer_message(db, conv.id, "hi there")
    assert exc.value.daily_limit and "temporarily unavailable" in exc.value.message


def test_chat_retries_a_brief_provider_429_transparently(db):
    inner = scripted_llm(classification("smalltalk"))
    calls = {"n": 0}

    def handler(messages, json_mode):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RateLimitError("429", retry_after=0.01)
        return inner._handler(messages, json_mode)

    flaky = MockLLM(handler=handler)
    flaky.name = "groq"  # only a remote, rate-limited provider gets the short retry
    set_llm(flaky)
    conv = cs.create_conversation(db)
    result = cs.send_customer_message(db, conv.id, "hello!")
    assert result.assistant_message is not None and calls["n"] >= 2


# ----------------------------------------------------------------------------- embedding model warm-up
def test_embedder_warm_up_loads_the_model_once_and_never_raises():
    from app.core.exceptions import ProviderError
    from app.providers.embeddings import EmbeddingProvider, set_embedder, warm_up_embedder

    class Counting(EmbeddingProvider):
        name, dim = "counting", 3

        def __init__(self):
            self.calls = 0

        def embed_documents(self, texts):
            self.calls += 1
            return [[0.0, 0.0, 1.0] for _ in texts]

    class Broken(Counting):
        def embed_documents(self, texts):
            raise ProviderError("Could not load embedding model: offline")

    ok = Counting()
    set_embedder(ok)
    try:
        assert warm_up_embedder() is not None and ok.calls == 1
        set_embedder(Broken())
        assert warm_up_embedder() is None  # logged, not raised: the app still starts and loads the model on first use
    finally:
        set_embedder(None)
