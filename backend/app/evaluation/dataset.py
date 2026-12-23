from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

EVAL_DATA_DIR = Path(__file__).resolve().parents[2] / "eval_data"


Category = Literal["factual", "multi_condition", "multi_section", "unsupported", "ambiguous", "assumption_trap", "escalation"]


class EvalCase(BaseModel):
    id: str
    question: str
    expected_behavior: Literal["answer", "abstain", "escalate"]
    category: Category | None = None
    # Section labels (as shown in citations) whose chunks must reach the model; checks retrieval finer than a whole document.

    expected_sections: list[str] = Field(default_factory=list)
    # Gold evidence anchors. Each inner list contains acceptable phrase variants
    # that identify one required piece of evidence in a retrieved passage.
    expected_evidence: list[list[str]] = Field(default_factory=list)
    # The reply must openly say that part of the question is not covered by the documents (a plain "I couldn't
    # find that" fallback, or an answer that ends with a "not specified" note). Checked structurally, not by wording.
    expects_gap: bool = False
    expected_facts: list[str | list[str]] = Field(default_factory=list)
    expected_documents: list[str] = Field(default_factory=list)
    must_not_contain: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _answer_cases_need_labels(self) -> "EvalCase":
        if self.expected_behavior == "answer" and not self.expected_documents:
            raise ValueError(f"case {self.id}: 'answer' cases need expected_documents")
        if (
            self.expected_behavior == "answer"
            and not self.expected_evidence
            and self.expected_facts
        ):
            self.expected_evidence = [
                [fact] if isinstance(fact, str) else list(fact)
                for fact in self.expected_facts
            ]
        return self


class EvalDataset(BaseModel):
    name: str
    description: str = ""
    documents: list[str] = Field(default_factory=list)
    cases: list[EvalCase]

    @model_validator(mode="after")
    def _unique_ids(self) -> "EvalDataset":
        ids = [c.id for c in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate case ids")
        return self


def load_dataset(path: Path | str) -> EvalDataset:
    return EvalDataset.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def available_datasets() -> dict[str, Path]:
    return {p.stem.removesuffix("_dataset"): p for p in sorted(EVAL_DATA_DIR.glob("*_dataset.json"))}
