"""Searching a message topic by topic, and the 'our documents do not say' guard for remedies nobody mentions."""

import json

from app.agents.graph import run_agent
from app.agents.state import AgentDeps
from app.agents.validation import gap_with_remedies, unaddressed_remedies
from app.evaluation import runner
from app.evaluation.dataset import EvalCase
from app.providers.embeddings import HashEmbedder
from app.providers.llm import MockLLM
from app.rag.hybrid_search import HybridRetriever
from app.rag.queries import deterministic_queries, search_many, split_compound_question
from app.rag.types import RetrievalConfig, RetrievedChunk
from app.services.settings_service import get_assistant_settings
from app.tests.helpers import classification
from app.tests.test_grounding import acme

CFG = RetrievalConfig(similarity_threshold=0.2)


# ----------------------------------------------------------------------------- splitting
def test_a_message_is_split_by_sentence_and_by_question_clause():
    two_sentences = "The warranty does not cover my broken screen. Can I return the phone?"
    assert deterministic_queries(two_sentences) == ["The warranty does not cover my broken screen", "Can I return the phone"]
    clause = "How long does standard shipping take and what is the return window?"
    assert deterministic_queries(clause) == ["How long does standard shipping take?", "what is the return window?"]
    both = "Hi, I have a question. How long is shipping and when does support open?"
    assert deterministic_queries(both)[-2:] == ["How long is shipping?", "when does support open?"]


def test_an_ordinary_single_question_is_not_split():
    for q in ["Do you ship internationally?", "Can I return an opened item and get a refund?", "What are the shipping and handling fees?",
              "How long does it take?", "", "Hello."]:
        assert deterministic_queries(q) == [], q
    assert split_compound_question("What is the warranty period? Can I extend it?") == ["What is the warranty period?", "Can I extend it?"]


def test_parts_are_capped():
    assert len(deterministic_queries("One thing is true. Two things are true. Three things are true. Four things are true. Five things are true.")) == 4


def test_merge_gives_every_part_its_best_chunk_first(db, acme):
    r = HybridRetriever(db, HashEmbedder(384))
    merged, per = search_many(r, ["standard shipping time", "what is the return window?"], CFG)
    assert [c.section for c in merged[:2]] == ["Shipping policy", "Return policy"]
    assert [c.final_rank for c in merged] == list(range(1, len(merged) + 1))
    assert len(per) == 2


# ----------------------------------------------------------------------------- the assistant searches each part
def _agent(db, message: str, draft: dict | None = None, standalone: str | None = None):
    def handler(messages, json_mode):
        system = messages[0].content
        if "routing component" in system:
            return json.dumps(classification("question", standalone or message))  # the model returned NO sub-queries
        if "customer support assistant" in system:
            return json.dumps(draft or {"can_answer": False, "claims": []})
        raise AssertionError("unexpected prompt")

    st = get_assistant_settings(db)
    deps = AgentDeps(db=db, llm=MockLLM(handler=handler), embedder=HashEmbedder(384), settings=st, retrieval_config=CFG)
    return run_agent(deps, {"user_query": message, "conversation_id": "t", "conversation_history": [], "failed_attempts": 0,
                            "escalation_offered": False, "trace": []})


def test_a_two_sentence_message_reaches_both_sections(db, acme):
    message = "The warranty does not cover my broken screen. Can I return the phone?"
    state = _agent(db, message, standalone="warranty does not cover broken screen")  # the model's own query matches one topic only
    assert {c.section for c in state["retrieved_chunks"]} == {"Warranty policy", "Return policy"}
    assert any("_sub_queries" in t for t in state["trace"])
    assert len(state["retrieval_diagnostics"]["searches"]) >= 3  # the whole message plus each part


def test_retrieval_only_evaluation_uses_the_same_search(db, acme):
    case = EvalCase(id="c", question="Is physical damage covered by the warranty? Can I return the phone?", expected_behavior="answer",
                    expected_documents=["acme.txt"], expected_sections=["Warranty policy", "Return policy"])
    row = runner._retrieval_case(HybridRetriever(db, HashEmbedder(384)), case, CFG)
    assert row["section_recall_at_k"] == 1.0


# ----------------------------------------------------------------------------- remedy guard
def chunk(text: str) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=None, document_id=None, document_name="d", text=text, page_number=None, section="s", token_count=10)


def test_unaddressed_remedies_looks_only_at_what_the_customer_asked_and_the_evidence_says():
    warranty = [chunk("Electronic products have a 1-year manufacturer warranty. Physical damage and liquid damage are not covered.")]
    assert unaddressed_remedies("If my phone gets water damaged, will you replace it for free?", warranty) == ["a replacement"]
    assert unaddressed_remedies("Can I get a refund or an exchange?", warranty) == ["a refund", "an exchange"]
    assert unaddressed_remedies("How long is the warranty?", warranty) == []  # no remedy was asked for
    refunds = [chunk("Refunds are processed within 5-7 business days after inspection.")]
    assert unaddressed_remedies("How long do refunds take?", refunds) == []  # the evidence does talk about refunds
    assert unaddressed_remedies("Will you replace it?", warranty, gap="Our documents do not say whether a replacement is possible.") == []


def test_gap_note_goes_before_the_handover_offer():
    assert gap_with_remedies(None, ["a replacement"]) == (
        "Our documents do not say whether a replacement is available. Would you like me to connect you with a human support representative?")
    assert gap_with_remedies("Would you like me to connect you with a human agent?", ["a refund", "an exchange"]) == (
        "Our documents do not say whether a refund or an exchange are available. Would you like me to connect you with a human agent?")
    assert gap_with_remedies("kept", []) == "kept"


def test_an_answer_about_an_exclusion_must_also_say_the_documents_are_silent_on_the_remedy(db, acme):
    """Regression from a real run: asked 'will you replace it for free?', the model only wrote the exclusion."""
    draft = {"can_answer": True, "claims": [{"text": "Physical damage and liquid damage are not covered.", "sources": [1], "basis": "stated"}]}
    state = _agent(db, "If my phone gets water damaged, will you replace it for free?", draft, standalone="physical damage and liquid damage not covered")
    assert state["response_type"] == "answer"
    text = state["final_response"]
    assert "not covered" in text and "do not say whether a replacement is available" in text
    assert state["validation"]["checks"]["gap_note_added_for"] == ["a replacement"]
    assert state["gap_offered"] is True


def test_no_note_is_added_when_the_evidence_does_cover_the_remedy(db, acme):
    draft = {"can_answer": True, "claims": [{"text": "Refunds are processed within 5–7 business days after inspection.", "sources": [1], "basis": "stated"}]}
    state = _agent(db, "How long do refunds take to process?", draft, standalone="refunds processed business days inspection")
    assert state["response_type"] == "answer" and "do not say" not in state["final_response"]
    assert "gap_note_added_for" not in state["validation"]["checks"]
