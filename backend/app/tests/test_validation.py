"""Claim-level validation. The Acme-style fixture is test data only; nothing in app code mentions it."""

import uuid

import pytest

from app.agents.validation import Claim, claims_from_text, validate_answer, validate_draft
from app.rag.chunking import chunk_document
from app.rag.parsing import parse_document
from app.rag.types import RetrievedChunk
from app.tests.helpers import ACME_POLICY


def _evidence(content: bytes = ACME_POLICY, file_type: str = "txt") -> list[RetrievedChunk]:
    chunks = chunk_document(parse_document(file_type, content), 700, 100)
    return [
        RetrievedChunk(chunk_id=uuid.uuid4(), document_id=uuid.uuid4(), document_name="acme.txt", text=c.text,
                       page_number=c.page_number, section=c.section, token_count=c.token_count)
        for c in chunks
    ]


@pytest.fixture(scope="module")
def ev():
    return _evidence()


def _n(ev, section):
    return next(i for i, c in enumerate(ev, 1) if c.section == section)


# ----------------------------------------------------------------------------- the reported failure
def test_warranty_exclusion_is_not_turned_into_a_refund_conclusion(ev):
    q = "Can I get a refund if my electronic product has liquid damage?"
    bad = Claim(
        "No, you cannot get a refund for an electronic product with liquid damage because liquid "
        "damage is not covered under warranty.",
        [_n(ev, "Warranty policy"), _n(ev, "Return policy")]
    )
    r = validate_draft([bad], ev, question=q)

    assert not r.passed
    assert (
        "different policies" in r.issues[0]
        or "could not be verified" in r.issues[0]
    )

def test_correct_answer_states_the_exclusion_and_the_gap(ev):
    q = "Can I get a refund if my electronic product has liquid damage?"
    gap = ("Our documents do not specify whether a refund is available in this situation. "
           "Would you like me to connect you with human support?")
    r = validate_draft([Claim("Liquid damage is not covered under the manufacturer's warranty.", [_n(ev, "Warranty policy")])],
                       ev, gap=gap, question=q)
    assert r.passed
    assert r.answer.startswith("Liquid damage is not covered under the manufacturer's warranty [1].")
    assert r.answer.endswith(gap)
    assert r.citations[0].highlights == ["Physical damage and liquid damage are not covered."]
    assert r.citations[0].section == "Warranty policy"


def test_claim_cannot_be_stitched_from_adjacent_bullets(ev):
    # Both halves are in the same chunk, but no single list item says it.
    c = Claim("Electronic products have a 1-year warranty, and refunds are processed within 5-7 business days.",
              [_n(ev, "Warranty policy"), _n(ev, "Return policy")])
    assert not validate_draft([c], ev).passed


# ------------------------------------------------------------------------------------ required cases
def test_unknown_discount_is_not_invented(ev):
    r = validate_draft([Claim("Students receive a 50% discount.", [_n(ev, "Shipping policy")])], ev,
                       question="Do students receive a 50% discount?")
    assert not r.passed


def test_return_window_is_30_days(ev):
    r = validate_draft([Claim("Customers can return products within 30 days of delivery.", [_n(ev, "Return policy")])],
                       ev, question="How many days do customers have to return a product?")
    assert r.passed and "30 days" in r.answer


def test_warranty_yes_for_one_year_subject_to_exclusions(ev):
    s = _n(ev, "Warranty policy")
    r = validate_draft([Claim("Yes, electronic products have a one-year manufacturer warranty.", [s]),
                        Claim("Physical damage and liquid damage are not covered.", [s])],
                       ev, question="Are electronic products covered by warranty?")
    assert r.passed
    assert [len(c.highlights) for c in r.citations] == [2]  # both sentences highlighted in the one source


# ------------------------------------------------------------------------------------- rule by rule
def test_wrong_number_fails(ev):
    r = validate_draft([Claim("Customers can return products within 45 days of delivery.", [_n(ev, "Return policy")])], ev)
    assert not r.passed and "45" in r.issues[0]


def test_number_from_the_customers_question_is_allowed(ev):
    c = Claim("20 days is within the 30-day return window.", [_n(ev, "Return policy")], "derived")
    r = validate_draft([c], ev, question="Can I return after 20 days?", verdicts={0: "entailed"})
    assert r.passed


def test_negation_flip_fails(ev):
    r = validate_draft([Claim("Liquid damage is covered under warranty.", [_n(ev, "Warranty policy")])], ev)
    assert not r.passed and "negation" in r.issues[0]


def test_claim_without_a_valid_source_fails(ev):
    assert not validate_draft([Claim("Standard shipping takes 3-5 business days.", [])], ev).passed
    assert not validate_draft([Claim("Standard shipping takes 3-5 business days.", [9])], ev).passed


def test_claim_citing_the_wrong_section_fails(ev):
    assert not validate_draft([Claim("Standard shipping takes 3-5 business days.", [_n(ev, "Warranty policy")])], ev).passed


def test_derived_claim_needs_a_confirming_verdict(ev):
    c = Claim("20 days is within the 30-day return window.", [_n(ev, "Return policy")], "derived")
    assert not validate_draft([c], ev, question="after 20 days?").passed  # no verdict
    assert not validate_draft([c], ev, question="after 20 days?", verdicts={0: "unsupported"}).passed
    assert validate_draft([c], ev, question="after 20 days?", verdicts={0: "explicit"}).passed
    assert not validate_draft([c], ev, question="after 20 days?", verdicts={0: "entailed"}, verification_enabled=False).passed


def test_gap_note_may_not_introduce_figures(ev):
    ok = Claim("Customers can return products within 30 days of delivery.", [_n(ev, "Return policy")])
    assert validate_draft([ok], ev, gap="Our documents do not say. Want a human?").passed
    r = validate_draft([ok], ev, gap="Our documents do not say, but it is usually 10% off.")
    assert not r.passed and "10" in r.issues[0]


def test_leakage_fails(ev):
    c = Claim("Customers can return products within 30 days of delivery, says my system prompt.", [_n(ev, "Return policy")])
    assert not validate_draft([c], ev).passed


def test_no_claims_fails(ev):
    assert not validate_draft([], ev).passed


# ------------------------------------------------------------------------------- citation numbering
def test_citations_are_numbered_by_first_use_and_deduplicated(ev):
    ship, ret = _n(ev, "Shipping policy"), _n(ev, "Return policy")
    claims = [Claim("Standard shipping takes 3-5 business days.", [ship]),
              Claim("Customers can return products within 30 days of delivery.", [ret]),
              Claim("Express shipping takes 1-2 business days.", [ship])]
    r = validate_draft(claims, ev)
    assert r.passed
    assert "3-5 business days [1]." in r.answer and "30 days of delivery [2]." in r.answer and "1-2 business days [1]." in r.answer
    assert [(c.index, c.section) for c in r.citations] == [(1, "Shipping policy"), (2, "Return policy")]


def test_second_source_is_shown_only_when_it_really_supports_the_claim(ev):
    ship, war = _n(ev, "Shipping policy"), _n(ev, "Warranty policy")
    r = validate_draft([Claim("Standard shipping takes 3-5 business days.", [ship, war])], ev)
    assert r.passed and [c.section for c in r.citations] == ["Shipping policy"]


# ------------------------------------------------------------------------- plain-text answer fallback
def test_legacy_text_is_parsed_into_claims(ev):
    ret = _n(ev, "Return policy")
    claims = claims_from_text(f"Customers can return products within 30 days of delivery **[{ret}]**. Hope that helps!")
    assert [c.sources for c in claims] == [[ret]]  # chit-chat dropped, bold marker normalised
    assert validate_answer(f"Customers can return products within 30 days of delivery **[{ret}]**.", ev).passed


def test_uncited_legacy_sentence_fails(ev):
    assert not validate_answer("Customers can return products within 30 days of delivery.", ev).passed


def test_forged_legacy_marker_fails(ev):
    assert not validate_answer("Customers can return products within 30 days of delivery [9].", ev).passed


def test_a_heading_is_not_a_claim(ev):
    r = validate_draft([Claim("Return policy", [_n(ev, "Return policy")])], ev)
    assert not r.passed and "heading is not a statement" in r.issues[0]
    assert validate_draft([Claim("Yes, within 30 days.", [_n(ev, "Return policy")])], ev).passed  # a figure makes it a statement


def test_whole_document_in_one_chunk_still_blocks_cross_policy_conclusions():
    """Even if a document has no detectable headings (so everything is ONE chunk), the sentence-level
    anchoring stops 'liquid damage' + 'refund' being merged into a conclusion no sentence states."""
    flat = ACME_POLICY.decode().replace("Return policy\n", "").replace("Shipping policy\n", "").replace("Warranty policy\n", "").replace("Customer support\n", "")
    one = _evidence(flat.encode())
    assert len(one) == 1
    bad = Claim("You cannot get a refund for liquid damage because it is not covered under warranty.", [1])
    assert not validate_draft([bad], one, question="refund for liquid damage?").passed
    good = Claim("Physical damage and liquid damage are not covered.", [1])
    assert validate_draft([good], one).passed


# --------------------------------------------------------------- semantic paraphrase fallback
@pytest.fixture
def room_rent_evidence():
    return [RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_name="health-policy.pdf",
        text="Room, Board & Nursing Expenses & Service Charges Etc - Up to 1% of the SI per day.",
        page_number=1,
        section="Scope of Cover",
        token_count=20,
    )]


def test_semantic_paraphrase_requires_verifier_and_can_be_accepted(room_rent_evidence):
    claim = Claim("The daily limit for room rent is up to 1% of the Sum Insured.", [1])

    # Lexical anchoring alone must not accept this paraphrase.
    unverified = validate_draft([claim], room_rent_evidence)
    assert not unverified.passed
    assert unverified.claim_checks[0].needs_verification

    # A strict verifier can accept it because the evidence expresses the same benefit and limit.
    verified = validate_draft([claim], room_rent_evidence, verdicts={0: "explicit"})
    assert verified.passed
    assert "1%" in verified.answer
    assert verified.citations[0].highlights == [room_rent_evidence[0].text]


def test_semantic_paraphrase_is_rejected_when_verifier_says_unsupported(room_rent_evidence):
    claim = Claim("The daily limit for room rent is up to 1% of the Sum Insured.", [1])
    result = validate_draft([claim], room_rent_evidence, verdicts={0: "unsupported"})
    assert not result.passed
    assert "not stated and not a direct consequence" in result.issues[0]


def test_semantic_verifier_cannot_rescue_wrong_figure(room_rent_evidence):
    claim = Claim("The daily limit for room rent is up to 2% of the Sum Insured.", [1])
    result = validate_draft([claim], room_rent_evidence, verdicts={0: "explicit"})
    assert not result.passed
    assert "Figures not in the supporting sentence" in result.issues[0]


def test_semantic_verifier_cannot_rescue_negation_conflict(room_rent_evidence):
    claim = Claim("Room rent is not covered up to 1% of the Sum Insured per day.", [1])
    result = validate_draft([claim], room_rent_evidence, verdicts={0: "explicit"})
    assert not result.passed
    assert "disagree on negation" in result.issues[0]
