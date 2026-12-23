"""What the assistant said and what it was shown, captured per evaluated question.

A saved evaluation row has to be self-contained: reviewing a verdict, re-running only the judge after a failure
(Continue), or adding further checks later must not depend on the live database, which may have been re-indexed
since. The snapshot therefore stores the claims with their per-claim validation result and the full text of every
retrieved passage, keyed by the stable ``chunk_id``.

Numbering, which is easy to get wrong (see defect D1):
  * ``evidence[i].n`` is the passage number used in the model's evidence prompt, i.e. retrieval order, 1-based.
    A claim's ``sources`` use this numbering.
  * A citation's ``display`` is the [n] marker the customer sees. Markers are renumbered by first appearance in
    the final answer, so ``display`` and ``n`` differ whenever the answer does not cite passages in retrieval
    order. The only stable link between the two is ``chunk_id``.
"""

from __future__ import annotations

from typing import Any

SNAPSHOT_VERSION = 1


def build_snapshot(state: dict[str, Any]) -> dict[str, Any]:
    chunks = list(state.get("retrieved_chunks") or [])
    evidence = [
        {
            "n": n,
            "chunk_id": str(c.chunk_id),
            "document": c.document_name,
            "page": c.page_number,
            "section": c.section,
            "text": c.text,
        }
        for n, c in enumerate(chunks, 1)
    ]
    n_by_chunk = {e["chunk_id"]: e["n"] for e in evidence}
    validation = state.get("validation") or {}
    claims = list((validation.get("checks") or {}).get("claims") or [])
    citations = [
        {"display": c.index, "chunk_id": str(c.chunk_id), "evidence_n": n_by_chunk.get(str(c.chunk_id)),
         "document": c.document_name, "section": c.section, "highlights": list(c.highlights or [])}
        for c in (state.get("citations") or [])
    ]
    return {"version": SNAPSHOT_VERSION, "claims": claims, "evidence": evidence, "citations": citations}


class SnapshotError(ValueError):
    """The snapshot cannot supply the evidence a check needs (missing or inconsistent)."""


def cited_evidence(snapshot: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The passages the answer cites, in display order, resolved through ``chunk_id`` (never through the display
    number). Raises ``SnapshotError`` if there is no snapshot or a citation points at a passage that was not stored."""
    if not snapshot or not snapshot.get("evidence"):
        raise SnapshotError("no evidence snapshot was stored for this answer")
    by_chunk = {e["chunk_id"]: e for e in snapshot["evidence"]}
    out: list[dict[str, Any]] = []
    for citation in sorted(snapshot.get("citations") or [], key=lambda c: c["display"]):
        passage = by_chunk.get(citation["chunk_id"])
        if passage is None:
            raise SnapshotError(f"citation [{citation['display']}] points at a passage that was not retrieved")
        if passage not in out:
            out.append(passage)
    if not out:
        raise SnapshotError("the answer has no citations to check against")
    return out
