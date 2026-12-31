"""Regression: bare items of an exclusions list, using the text extracted from the real PDF."""

from __future__ import annotations

import uuid

import pytest

from app.agents.validation import Claim, validate_draft
from app.rag.types import RetrievedChunk

TEXT = (
    "6. Treatment outside India. 7. Epidemics recognized by WHO or/and Indian government. Government screening "
    "programs, etc are not covered by this policy.\n\n"
    "8. War, invasion and hostilities. 14. External medical equipment used at home. 15. Dental treatment or surgery "
    "of any kind unless required as a result of Accidental Bodily Injury to natural teeth requiring "
    "hospitalization treatment. 16. Convalescence, general debility. 10. Circumcision unless necessary for an "
    "illness not excluded hereunder."
)


def run(claim: str):
    chunk = RetrievedChunk(uuid.uuid4(), uuid.uuid4(), "policy.pdf", TEXT, 4, None, 200)
    return validate_draft([Claim(claim, [1])], [chunk])


@pytest.mark.parametrize("claim", [
    "Treatment outside India is not covered by this policy.",
    "Dental treatment or surgery of any kind is not covered unless required as a result of accidental bodily "
    "injury to natural teeth requiring hospitalization treatment.",
])
def test_exclusion_item_can_be_stated_as_not_covered(claim):
    result = run(claim)
    assert result.passed, result.issues


def test_exclusion_item_cannot_be_stated_as_covered():
    assert not run("Treatment outside India is covered by this policy.").passed
