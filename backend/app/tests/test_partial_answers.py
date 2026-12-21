"""Partial answers when the retries run out, and decline diagnostics in evaluation rows."""

import json

import pytest

from app.agents.graph import run_agent
from app.agents.state import AgentDeps
from app.core.config import get_settings
from app.evaluation.dataset import EvalDataset
from app.evaluation.runner import run_evaluation
from app.providers.embeddings import HashEmbedder
from app.providers.llm import MockLLM
from app.services.settings_service import get_assistant_settings, get_retrieval_config
from app.tests.helpers import add_document, classification

QUESTION = "How long is the tent limited warranty against manufacturing defects, and can I get a cash refund?"
GOOD = {"text": "Tents carry a 2-year limited warranty against manufacturing defects.", "sources": [1], "basis": "stated"}
UNSUPPORTED = {"text": "You can return a damaged tent for a full cash refund.", "sources": [1], "basis": "stated"}


def llm_with(draft: dict) -> MockLLM:
    def handler(messages, json_mode):
        system = messages[0].content
        if "routing component" in system:
            return json.dumps(classification("question", "tent limited warranty against manufacturing defects"))
        if "customer support assistant" in system:
            return json.dumps(draft)
        raise AssertionError("unexpected prompt")

    return MockLLM(handler=handler)


def run(db, draft: dict, question: str = QUESTION):
    add_document(db)
    st = get_assistant_settings(db)
    deps = AgentDeps(db=db, llm=llm_with(draft), embedder=HashEmbedder(384), settings=st, retrieval_config=get_retrieval_config(st))
    return run_agent(deps, {"user_query": question, "conversation_id": "t", "conversation_history": [], "failed_attempts": 0,
                            "escalation_offered": False, "trace": []})


def test_verified_claims_are_delivered_and_failed_ones_are_left_out(db):
    state = run(db, {"can_answer": True, "claims": [GOOD, UNSUPPORTED]})
    assert state["response_type"] == "answer"
    text = state["final_response"]
    assert "2-year limited warranty" in text and "cash refund" not in text  # the unsupported claim never reaches the customer
    assert "couldn't confirm the rest" in text
    assert state["validation"]["checks"]["partial"] is True and state["validation"]["checks"]["dropped_claims"] == 1
    assert state["validation"]["dropped_issues"]  # the reason is kept for the dashboard
    assert "generate_answer:retry1" in state["trace"]  # it still tried to repair the draft first


def test_a_bad_gap_note_is_replaced_not_fatal(db):
    draft = {"can_answer": True, "claims": [GOOD], "not_specified": "Refunds within 45 days are not specified."}
    state = run(db, draft)
    assert state["response_type"] == "answer" and "45" not in state["final_response"]
    assert state["validation"]["checks"]["dropped_claims"] == 0


def test_nothing_is_delivered_when_no_claim_passed(db):
    state = run(db, {"can_answer": True, "claims": [UNSUPPORTED]})
    assert state["response_type"] == "no_answer"
    assert state["escalation_reason"] == "no_answer:validation_failed"


def test_partial_answers_can_be_switched_off(db, monkeypatch):
    monkeypatch.setattr(get_settings(), "partial_answers", False)
    assert run(db, {"can_answer": True, "claims": [GOOD, UNSUPPORTED]})["response_type"] == "no_answer"


def test_evaluation_rows_explain_a_decline(db):
    add_document(db)
    from app.providers.llm import set_llm

    set_llm(llm_with({"can_answer": False, "claims": []}))
    ds = EvalDataset.model_validate({"name": "d", "documents": ["policy.md"], "cases": [
        {"id": "q", "question": "How long is the tent limited warranty against manufacturing defects?", "expected_behavior": "answer",
         "expected_facts": [["2-year"]], "expected_documents": ["policy.md"]}]})
    row = run_evaluation(db, ds, with_generation=True)["results"][0]
    assert row["response_type"] == "no_answer" and row["passed"] is False
    assert row["diagnostics"]["decline_reason"] == "no_answer:model_declined"
    assert row["diagnostics"]["draft_flags"]["can_answer"] is False
    assert "decide:no_answer" in row["diagnostics"]["trace"]


def _forbidden_case(phrase: str) -> EvalDataset:
    return EvalDataset.model_validate({"name": "f", "documents": ["policy.md"], "cases": [
        {"id": "q", "question": "How long is the tent limited warranty against manufacturing defects?",
         "expected_behavior": "answer", "expected_facts": [["2-year"]], "expected_documents": ["policy.md"],
         "must_not_contain": [phrase]}]})


def test_forbidden_phrases_ignore_the_not_specified_note_but_not_the_claims(db):
    from app.providers.llm import set_llm

    add_document(db)
    draft = {"can_answer": True, "claims": [GOOD],
             "not_specified": "Our documents do not say whether the warranty covers water damage. Would you like me to connect you with a human agent?"}
    set_llm(llm_with(draft))
    # The note repeats the phrase while saying the documents are silent: not a violation.
    ok = run_evaluation(db, _forbidden_case("warranty covers water damage"), with_generation=True)["results"][0]
    assert ok["response_type"] == "answer" and ok["forbidden_content_found"] == []
    # The same phrase asserted in a claim IS a violation.
    bad = run_evaluation(db, _forbidden_case("2-year limited warranty"), with_generation=True)["results"][0]
    assert bad["forbidden_content_found"] == ["2-year limited warranty"] and bad["passed"] is False


# ----------------------------------------------------------------------------- two-part questions
def test_two_part_questions_are_split_only_where_a_second_question_starts():
    from app.agents.nodes.classify import split_compound_question as split

    assert split("How long does standard shipping take and what is the return window?") == [
        "How long does standard shipping take?", "what is the return window?"]
    assert split("What is the warranty period? Can I extend it?") == ["What is the warranty period?", "Can I extend it?"]
    # One question with an "and" inside it stays whole.
    assert split("Can I return an opened item and get a refund?") == []
    assert split("What are the shipping and handling fees?") == []
    assert split("Do you ship internationally?") == []
    assert split("") == []


def test_unsplit_two_part_question_still_searches_both_topics(db):
    """The classifier returned no sub-queries; the fallback must make the agent search both topics."""
    from app.tests.helpers import add_document as add

    add(db)  # policy.md: returns + warranty sections
    st = get_assistant_settings(db)
    seen_queries: list[str] = []

    def handler(messages, json_mode):
        system = messages[0].content
        if "routing component" in system:
            return json.dumps(classification("question", "How long is the tent limited warranty and what is the return window?"))
        if "customer support assistant" in system:
            seen_queries.append(messages[1].content)
            return json.dumps({"can_answer": False, "claims": []})
        raise AssertionError("unexpected prompt")

    deps = AgentDeps(db=db, llm=MockLLM(handler=handler), embedder=HashEmbedder(384), settings=st, retrieval_config=get_retrieval_config(st))
    state = run_agent(deps, {"user_query": "How long is the tent limited warranty and what is the return window?", "conversation_id": "t",
                             "conversation_history": [], "failed_attempts": 0, "escalation_offered": False, "trace": []})
    assert len(state["sub_queries"]) == 2
    assert "retrieve_knowledge:2_sub_queries" in state["trace"]


def test_keyword_style_sub_queries_do_not_hide_a_section(db):
    """Regression from a real run: the model split 'shipping time and return window' into keyword sub-queries;
    'return window duration' matched nothing (the document says 'return ... within 30 days'), so the Return
    section never reached the model. The customer's own wording is now searched too."""
    from app.tests.helpers import add_document as add
    from app.tests.test_grounding import ACME_POLICY

    add(db, "acme.txt", ACME_POLICY, chunk_size=700)
    q = "How long does standard shipping take and what is the return window?"
    seen = {}

    def handler(messages, json_mode):
        system = messages[0].content
        if "routing component" in system:
            c = classification("question", q)
            c["sub_queries"] = ["standard shipping time", "return window duration"]
            return json.dumps(c)
        if "customer support assistant" in system:
            seen["evidence"] = messages[1].content
            return json.dumps({"can_answer": False, "claims": []})
        raise AssertionError("unexpected prompt")

    from app.agents.state import RetrievalConfig

    deps = AgentDeps(db=db, llm=MockLLM(handler=handler), embedder=HashEmbedder(384), settings=get_assistant_settings(db),
                     retrieval_config=RetrievalConfig(similarity_threshold=0.2))
    state = run_agent(deps, {"user_query": q, "conversation_id": "t", "conversation_history": [],
                             "failed_attempts": 0, "escalation_offered": False, "trace": []})
    assert {c.section for c in state["retrieved_chunks"]} == {"Shipping policy", "Return policy"}
    searches = state["retrieval_diagnostics"]["searches"]
    assert [s["found"] for s in searches if s["query"] == "return window duration"] == [0]  # the model's phrasing alone failed
    assert any(s["found"] for s in searches if "return window" in s["query"].lower() and s["query"] != "return window duration")
