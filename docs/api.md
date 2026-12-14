# API reference

Interactive docs (generated from the code, always current): `http://localhost:8000/docs`.
This page is the human-readable map. Base path `/api`. JSON everywhere except file upload (multipart).

## Conventions

* **Auth.** Admin endpoints need `Authorization: Bearer <token>` from `POST /api/auth/login`. Customer chat endpoints are unauthenticated: the conversation UUID returned on creation is the capability token for that conversation.
* **Errors** share one shape: `{"error": {"code": "not_found", "message": "…", "details": {…}}}`. Validation errors use `code: "validation_error"`. Provider problems (missing key, unreachable Ollama, bad model output) return a clear `message` rather than a bare 500.
* **Rate limits** (in-memory, per process): chat and login endpoints return `429` when exceeded.
* **Pagination**: paged lists accept `limit` (default 50, max 200) and `offset`, and return `items`, `total`, `limit`, `offset`.

## Health

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness plus database check. No auth. |

## Auth

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/auth/login` | `{email, password}` → `{access_token, token_type}`. Rate limited. |
| GET | `/api/auth/me` | Current admin. |

## Customer chat (no auth)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/chat/config` | Public assistant name, welcome message, disclaimer. |
| POST | `/api/chat/conversations` | Start a conversation. Returns its `id`. |
| GET | `/api/chat/conversations/{id}` | Messages so far (public fields only). |
| POST | `/api/chat/conversations/{id}/messages` | `{content}` → the assistant reply, its citations, and conversation status. Runs the agent. |
| POST | `/api/chat/conversations/{id}/close` | Customer ends the conversation. |
| GET | `/api/chat/conversations/{id}/citations/{chunk_id}` | Source passage for a citation. Only chunks actually cited in that conversation are returned. |

Message response shape (abridged):

```json
{
  "message": {"id": "…", "role": "assistant", "content": "Returns are accepted within 30 days [1].",
              "citations": [{"index": 1, "chunk_id": "…", "document_title": "Returns policy", "section": "Eligibility", "highlights": ["Returns are accepted within 30 days of delivery."]}]},
  "status": "open",
  "escalated": false
}
```

When a conversation is escalated (`status: "escalated"`) the assistant stays silent and the response says it is awaiting a person.
A closed conversation returns `409`. Sending to a resolved one reopens it.

## Documents (admin)

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/documents` | Multipart upload (`file`). `202`: stored, indexing runs in the background. Validates extension, size, magic bytes. |
| GET | `/api/documents` | List with status (`uploaded` / `processing` / `indexed` / `failed`) and chunk counts. |
| GET | `/api/documents/{id}` | Detail including the ingestion log. |
| GET | `/api/documents/{id}/chunks` | Chunk previews (what retrieval actually searches). |
| POST | `/api/documents/{id}/reindex` | Re-parse, re-chunk, re-embed. |
| DELETE | `/api/documents/{id}` | Removes the document and its chunks. `204`. |

## Knowledge base (admin)

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/knowledge-base/search` | `{query, config?}` (`config` optionally overrides the saved retrieval settings for experiments) → retrieved chunks with vector similarity, keyword rank, fused score, plus diagnostics (what was gated or quarantined and why). Runs retrieval only: no LLM call. |

## Conversations and escalations (admin)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/conversations` | Paged list; filters: `status` (open/escalated/resolved/closed), `q`, `customer_id`, `unanswered`. |
| GET | `/api/conversations/{id}` | Full transcript with per-message metadata (route, retrieval, validation, confidence indicators). |
| POST | `/api/conversations/{id}/reply` | `{content}` → human reply stored in the transcript. |
| POST | `/api/conversations/{id}/resolve` | `{note?}` → marks resolved. |
| GET | `/api/escalations` | List, filter by status. |
| GET | `/api/escalations/{id}` | Detail with the conversation. |
| POST | `/api/escalations/{id}/review` | Move `pending` → `in_review`. |
| POST | `/api/escalations/{id}/reply` | Human reply. |
| POST | `/api/escalations/{id}/resolve` | Resolve with an optional note. |

Escalation reasons: `human_requested`, `sensitive_topic`, `business_rule`, `repeated_failure`.
Escalation is in-app only. Nothing is emailed or sent to an external ticketing system.

## Assistant settings (admin)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/settings` | Current settings (single row). |
| PUT | `/api/settings` | Update name, instructions, tone, welcome/fallback/escalation messages, retrieval parameters, escalation phrases, business rules. Values are range-validated. |

## Overview (admin)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/overview` | Counts and recent activity computed from the database at request time. Nothing is cached or hardcoded. |

## Evaluation (admin)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/evaluation/datasets` | Datasets available on disk. |
| POST | `/api/evaluation/datasets/{name}/seed` | Index the dataset's sample documents into the knowledge base. |
| GET | `/api/evaluation/runs` | Past runs. |
| POST | `/api/evaluation/runs` | Start a run (`202`); executes in the background. |
| GET | `/api/evaluation/runs/{id}` | Status, summary metrics, per-case results. |


## Citation objects

`index` (display number, contiguous and in reading order), `chunk_id`, `document_id`, `document_name`, `page_number` (null unless the format has pages), `section` (null if the source has no headings), `snippet`, and `highlights`: exact sentences of the source that support the answer (may be empty on messages saved by earlier versions). Citations are stored with the message, so they are identical after a page refresh.

Admin message `meta.validation.checks.claims` lists each claim with `passed`, `issues`, `coverage`, `supporting_sentence` and the verifier verdict for derived claims.
