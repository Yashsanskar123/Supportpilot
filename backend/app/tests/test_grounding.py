"""End-to-end grounding behaviour of the agent with a scripted (mock) LLM and the real database/retrieval.

The Acme-style document is test data. Regression tests for the reported failures live here.
"""

import pytest

from app.agents.graph import run_agent
from app.agents.state import AgentDeps
from app.providers.embeddings import HashEmbedder
from app.rag.types import RetrievalConfig
from app.services.settings_service import get_assistant_settings
from app.tests.helpers import ACME_POLICY, add_document, answer, claims_answer, classification, dynamic_llm, scripted_llm

LIQUID_Q = "Can I get a refund if my electronic product has liquid damage?"
GAP = ("Our documents do not specify whether a refund is available in this situation. "
       "Would you like me to connect you with human support?")


@pytest.fixture()
def acme(db):
    add_document(db, "acme.txt", ACME_POLICY, chunk_size=700)


def _run(db, llm, query, **state):
    deps = AgentDeps(db=db, llm=llm, embedder=HashEmbedder(384), settings=get_assistant_settings(db),
                     retrieval_config=RetrievalConfig(similarity_threshold=0.2))
    initial = {"user_query": query, "conversation_id": "t", "conversation_history": [], "failed_attempts": 0,
               "escalation_offered": False, "trace": []}
    initial.update(state)
    return run_agent(deps, initial)


def _cls(q):
    return classification("question", q)


# ------------------------------------------------------------------ the reported failure (Test C)
def test_liquid_damage_refund_regression_first_draft_conflates_second_is_correct(db, acme):
    conflated = "No, you cannot get a refund for an electronic product with liquid damage because liquid damage is not covered under warranty."

    def build(ids, prompt, attempt):
        if attempt == 1:
            return claims_answer([(conflated, sorted(ids.values()))])
        assert "rejected by the fact-checker" in prompt  # the rejection reasons are fed back
        return claims_answer([("Liquid damage is not covered under the manufacturer's warranty.", [ids["Warranty policy"]])], gap=GAP)

    s = _run(db, dynamic_llm(_cls(LIQUID_Q), build), LIQUID_Q)
    assert s["response_type"] == "answer" and not s["escalation_required"]
    text = s["final_response"]
    assert "not covered under the manufacturer's warranty" in text
    assert "do not specify whether a refund" in text
    assert "cannot get a refund" not in text
    assert s["generation_attempts"] == 2 and "generate_answer:retry1" in s["trace"]
    assert s["gap_offered"] is True  # a following "yes" is treated as accepting the human hand-over
    assert [c.section for c in s["citations"]] == ["Warranty policy"]


def test_liquid_damage_refund_regression_persistent_conflation_is_never_delivered(db, acme):
    conflated = "You cannot get a refund because liquid damage is not covered under warranty."

    def build(ids, prompt, attempt):
        return claims_answer([(conflated, sorted(ids.values()))])

    s = _run(db, dynamic_llm(_cls(LIQUID_Q), build), LIQUID_Q)
    assert s["response_type"] == "no_answer"
    assert "cannot get a refund" not in s["final_response"]
    assert s["failed_attempts"] == 1 and s["generation_attempts"] == 2


def test_inferred_refund_denial_is_rejected_by_the_verifier(db, acme):
    """Even when the model labels the leap as 'derived', the strict verifier must confirm it."""
    def build(ids, prompt, attempt):
        return claims_answer([("Liquid damage is not covered under the manufacturer's warranty.", [ids["Warranty policy"]]),
                              ("So liquid-damaged electronics are not eligible for a refund.", [ids["Warranty policy"]], "derived")], gap=None)

    verify = {"verdicts": [{"id": 1, "verdict": "unsupported", "reason": "warranty exclusion says nothing about refunds"}]}
    s = _run(db, dynamic_llm(_cls(LIQUID_Q), build, verify=verify), LIQUID_Q)
    # The unverifiable refund conclusion is dropped; the verified exclusion is still delivered, with a note.
    assert s["response_type"] == "answer" and s["validation"]["checks"]["partial"] is True
    assert "Liquid damage is not covered" in s["final_response"]
    assert "not eligible for a refund" not in s["final_response"]
    assert "couldn't confirm the rest" in s["final_response"]


# ------------------------------------------------------------------------------ required behaviours
def test_students_discount_is_not_invented(db, acme):
    q = "Do students receive a 50% discount?"

    def build(ids, prompt, attempt):  # a model that tries to invent it anyway
        return claims_answer([("Students receive a 50% discount.", [next(iter(ids.values()), 1)])])

    s = _run(db, dynamic_llm(_cls(q), build), q)
    assert s["response_type"] == "no_answer"
    assert "50%" not in s["final_response"]


def test_return_window_answer_is_30_days(db, acme):
    q = "How many days do customers have to return a product?"
    build = lambda ids, p, a: claims_answer([("Customers can return products within 30 days of delivery.", [ids["Return policy"]])])
    s = _run(db, dynamic_llm(_cls(q), build), q)
    assert s["response_type"] == "answer" and "30 days" in s["final_response"] and "[1]" in s["final_response"]
    assert s["citations"][0].highlights == ["Customers can return products within 30 days of delivery."]


def test_warranty_yes_for_one_year_with_exclusions(db, acme):
    q = "Are electronic products covered by warranty?"
    w = lambda ids: ids["Warranty policy"]
    build = lambda ids, p, a: claims_answer([("Yes, electronic products have a 1-year manufacturer warranty.", [w(ids)]),
                                              ("Physical damage and liquid damage are not covered.", [w(ids)])])
    s = _run(db, dynamic_llm(_cls(q), build), q)
    assert s["response_type"] == "answer"
    assert "1-year" in s["final_response"] and "not covered" in s["final_response"]


def test_multiple_documents_or_sections_can_be_cited_in_one_answer(db, acme):
    q = "How long does standard shipping take and what is the return window?"
    cls = classification("question", q)
    cls["sub_queries"] = ["how long does standard shipping take", "what is the return window"]
    build = lambda ids, p, a: claims_answer([("Standard shipping takes 3-5 business days.", [ids["Shipping policy"]]),
                                              ("Customers can return products within 30 days of delivery.", [ids["Return policy"]])])
    s = _run(db, dynamic_llm(cls, build), q)
    assert s["response_type"] == "answer"
    assert [c.index for c in s["citations"]] == [1, 2]
    assert {c.section for c in s["citations"]} == {"Shipping policy", "Return policy"}


# ------------------------------------------------------------------------------------- inference path
def test_directly_derived_claim_is_delivered_when_verified(db, acme):
    q = "Can I return a product after 20 days?"

    def build(ids, p, a):
        return claims_answer([("Yes, 20 days is within the 30-day return window.", [ids["Return policy"]], "derived"),
                              ("Products must be unused and in original packaging.", [ids["Return policy"]])])

    verify = {"verdicts": [{"id": 0, "verdict": "entailed", "reason": "20 < 30"}]}
    llm = dynamic_llm(_cls(q), build, verify=verify)
    s = _run(db, llm, q)
    assert s["response_type"] == "answer" and "20 days" in s["final_response"]
    verifier_prompts = [c[-1].content for c in llm.calls if "strict fact-checker" in c[0].content]
    assert len(verifier_prompts) == 1 and "CLAIM 0" in verifier_prompts[0] and "CLAIM 1" not in verifier_prompts[0]


def test_verifier_is_not_called_when_every_claim_is_stated(db, acme):
    q = "How many days do customers have to return a product?"
    build = lambda ids, p, a: claims_answer([("Customers can return products within 30 days of delivery.", [ids["Return policy"]])])
    s = _run(db, dynamic_llm(_cls(q), build, verify=None), q)  # verify=None raises if the verifier is called
    assert s["response_type"] == "answer"


# ---------------------------------------------------------------------------- citation notation
def test_bold_wrapped_markers_in_a_plain_text_answer_are_normalised(db, acme):
    q = "How many days do customers have to return a product?"

    def build(ids, p, a):  # a model that ignores the claims schema and writes text with **[n]** markers
        n = ids["Return policy"]
        return answer(f"Customers can return products within 30 days of delivery **[{n}]**.", sources=(n,))

    s = _run(db, dynamic_llm(_cls(q), build), q)
    assert s["response_type"] == "answer"
    assert "**" not in s["final_response"] and "[1]" in s["final_response"]


def test_markdown_in_claim_text_is_removed(db, acme):
    q = "How many days do customers have to return a product?"
    build = lambda ids, p, a: claims_answer([("Customers can return products within **30 days** of delivery.", [ids["Return policy"]])])
    s = _run(db, dynamic_llm(_cls(q), build), q)
    assert "**" not in s["final_response"] and "30 days" in s["final_response"]


def test_gap_only_answer_counts_as_a_failed_attempt(db, acme):
    q = "Do you offer gift wrapping?"
    build = lambda ids, p, a: {"can_answer": False, "needs_clarification": False, "claims": [], "not_specified": GAP}
    s = _run(db, dynamic_llm(_cls(q), build), q)
    assert s["response_type"] == "no_answer" and s["failed_attempts"] == 1



# ------------------------------------------------------------------------- multi-topic retrieval
def test_multi_topic_question_retrieves_every_topic(db, acme):
    q = "How long does standard shipping take and what is the return window?"
    cls = classification("question", q)
    cls["sub_queries"] = ["how long does standard shipping take", "what is the return window"]
    seen = {}

    def build(ids, p, a):
        seen.update(ids)
        return claims_answer([("Standard shipping: 3-5 business days.", [ids["Shipping policy"]]),
                              ("Customers can return products within 30 days of delivery.", [ids["Return policy"]])])

    s = _run(db, dynamic_llm(cls, build), q)
    assert {"Shipping policy", "Return policy"} <= set(seen)
    assert s["response_type"] == "answer"
    assert {c.section for c in s["citations"]} == {"Shipping policy", "Return policy"}
    assert any("_sub_queries" in t for t in s["trace"])  # searched topic by topic


def test_one_combined_query_misses_what_sub_queries_find(db, acme):
    """The defect that motivated sub-queries (measured with the offline lexical embedder): ONE combined search
    retrieves only one of the two sections the question needs."""
    from app.providers.embeddings import HashEmbedder
    from app.rag.hybrid_search import HybridRetriever

    q = "How long does standard shipping take and what is the return window?"
    result = HybridRetriever(db, HashEmbedder(384)).retrieve(q, RetrievalConfig(similarity_threshold=0.2))
    sections = {c.section for c in result.chunks}
    assert "Shipping policy" in sections and "Return policy" not in sections


def test_two_part_question_is_rescued_when_the_classifier_does_not_split_it(db, acme):
    """Same question, classifier returned no sub-queries (model variance): the fallback splits it, both sections arrive."""
    q = "How long does standard shipping take and what is the return window?"
    seen = {}

    def build(ids, p, a):
        seen.update(ids)
        return {"can_answer": False, "claims": []}

    _run(db, dynamic_llm(classification("question", q), build), q)
    assert {"Shipping policy", "Return policy"} <= set(seen)
