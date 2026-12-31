"""PDFs separate an "Exclusions" heading from its numbered items. The validator must accept a true
"X is excluded" claim for such an item, and must NOT accept a false one just because a negation word like "not"
happens to appear nearby (the most expensive mistake a policy assistant can make is telling a customer
something is not covered when it is, or the reverse)."""

import uuid

from app.agents.validation import Claim, validate_draft
from app.rag.types import RetrievedChunk


def evidence(text: str, section: str | None = None) -> list[RetrievedChunk]:
    return [RetrievedChunk(chunk_id=uuid.uuid4(), document_id=uuid.uuid4(), document_name="policy.pdf", text=text,
                           page_number=3, section=section, token_count=len(text.split()))]


EXCLUSIONS = "Exclusions\n5. Cosmetic surgery.\n6. Treatment outside India.\n7. Experimental treatment."


def passed(claim: str, ev, basis="stated") -> bool:
    return validate_draft([Claim(claim, [1], basis=basis)], ev, question="").passed


def test_a_true_exclusion_item_without_its_heading_is_accepted():
    assert passed("Treatment outside India is excluded.", evidence(EXCLUSIONS))


def test_the_heading_alone_is_enough_when_the_chunk_has_one():
    ev = evidence("5. Cosmetic surgery.\n6. Treatment outside India.", section="Exclusions")
    assert passed("Treatment outside India is excluded.", ev)


def test_a_positive_claim_about_an_excluded_item_is_rejected():
    r = validate_draft([Claim("Treatment outside India is covered.", [1])], evidence(EXCLUSIONS), question="")
    assert not r.passed and "disagree on negation" in " ".join(r.issues)


def test_an_unrelated_not_nearby_does_not_turn_a_benefit_into_an_exclusion():
    """The hole in the first version of this fix: any 'not'/'no' within 250 characters counted as 'exclusion context'."""
    ev = evidence("Premium is not refundable once the cooling-off period has ended. Cash payments are not accepted.\n"
                  "6. Treatment outside India.")
    r = validate_draft([Claim("Treatment outside India is excluded.", [1])], ev, question="")
    assert not r.passed and "disagree on negation" in " ".join(r.issues)


def test_a_benefit_with_an_amount_is_never_an_exclusion_even_right_after_the_word_exclusions():
    ev = evidence("Subject to the exclusions listed below, Ayurvedic treatment is covered up to INR 20,000 per policy period.")
    assert not passed("Ayurvedic treatment is excluded.", ev)
    assert passed("Ayurvedic treatment is covered up to INR 20,000 per policy period.", ev)


def test_the_exclusion_context_is_limited_to_the_text_just_before_the_item():
    far = "Exclusions\n1. Cosmetic surgery.\n" + ("Waiting periods are listed in the schedule. " * 12) + "\nBenefits\n9. Ambulance transport."
    assert not passed("Ambulance transport is excluded.", evidence(far))


def test_ordinary_claims_are_unaffected():
    ev = evidence("Customers can return products within 30 days of delivery.\nProducts must be unused.")
    assert passed("Customers can return products within 30 days of delivery.", ev)
    assert not passed("Customers cannot return products within 30 days of delivery.", ev)
