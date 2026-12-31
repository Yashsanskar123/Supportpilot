"""Regression: a "not cover" in a later numbered item must not negate an earlier item on the same PDF line."""

from __future__ import annotations

import uuid

import pytest

from app.agents.validation import Claim, validate_draft
from app.rag.types import RetrievedChunk

TEXT = (
    "12. Child Care: Insurer shall pay for the attendant escort charges of INR 500 for each completed day. "
    "Escort person includes any immediate family member. 13. Limit of Cataract - 15% of sum insured subject to "
    "maximum of INR 25000 per eye. 14. Accidental Hospitalisation - limit will be 125% subject to a maximum of "
    "INR 1,00,000/- 15. Alternative Treatment (Subject to Treatment taken in a government hospital ) - Ayurvedic "
    "Treatment Covered maximum 15% of Sum Insured per Policy period up to a maximum of INR 20000 & Homeopathy and "
    "Unani Treatment covered maximum 10% of Sum Insured per Policy period up to a maximum of INR 15000. "
    "16. Domiciliary Hospitalisation - Charges subject to 20% of the Sum Insured maximum up to INR 20000 whichever "
    "is less. however domiciliary hospitalisation benefits shall not cover:- a. Expenses incurred for pre and post "
    "Domiciliary Hospitalisation treatment."
)
CLAIM = "Ayurvedic Treatment is covered maximum 15% of Sum Insured per Policy period up to a maximum of INR 20000."


def run(claim: str, text: str = TEXT):
    chunk = RetrievedChunk(uuid.uuid4(), uuid.uuid4(), "policy.pdf", text, 2, None, 200)
    return validate_draft([Claim(claim, [1])], [chunk])


@pytest.mark.parametrize("text", [TEXT, TEXT.replace(" per Policy", "\nper Policy")])
def test_benefit_is_not_negated_by_a_neighbouring_item(text):
    result = run(CLAIM, text)
    assert result.passed, result.issues


def test_flipped_claim_is_still_rejected():
    assert not run(CLAIM.replace("is covered", "is not covered")).passed
