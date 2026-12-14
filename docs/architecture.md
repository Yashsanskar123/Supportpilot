# Architecture

## Components

```
React (Vite)  ──/api──►  FastAPI  ──►  services  ──►  PostgreSQL 16 (+ pgvector)
 customer chat            routes        documents        documents, chunks (vector + tsvector)
 admin dashboard          schemas       ingestion        conversations, messages, escalations
                          auth/limits   conversations    assistant_settings, eval_runs, users
                                        escalation
                                        evaluation  ──►  LangGraph agent ──► LLMProvider (Groq | Ollama | mock)
                                                    └──► HybridRetriever ──► EmbeddingProvider (Sentence Transformers | hash)
```

Layers are kept thin and one-directional: routes validate and delegate; services own transactions and business rules; the agent and
retriever hold no HTTP concerns; providers hide vendors behind two small interfaces. Everything is synchronous (sync SQLAlchemy,
sync endpoints run in FastAPI's threadpool), which keeps the code easy to read and test.

## Ingestion

Upload → validate (extension allow-list, size cap, magic bytes, zip-bomb guard for DOCX) → store the document row (`uploaded`)
→ background task: parse (PDF per page, DOCX/Markdown with headings, TXT) → normalise → structure-aware chunking
(defaults 700 tokens, 100 overlap, headings carried into the following chunk, no chunk over the limit) → embed in batches → insert
chunks. Status moves `uploaded → processing → indexed | failed`, with an ingestion log (JSONB) kept on the document. Re-index replaces
the chunks. Token counts are an approximation (regex-based), not the LLM tokenizer. Background tasks run in the API process and are
not durable.

## Retrieval and ranking

Each chunk has a 384-dim embedding (HNSW, cosine) and a generated `tsvector` (GIN) from its text.

1. **Vector search**: top `vector_candidates` (default 20) by cosine similarity.
2. **Keyword search**: top `keyword_candidates` (20) with PostgreSQL full-text search. The query is normalised to its significant terms and joined with OR, so a long customer question still matches a chunk containing most of the terms.
3. **Reciprocal Rank Fusion**: `score = Σ 1 / (rrf_k + rank)` with `rrf_k = 60`, over both lists. RRF fuses *ranks*, so no tuning is needed to reconcile cosine similarity with text-search scores that live on different scales.
4. **Relevance gate**: a fused candidate stays only if its vector similarity ≥ `similarity_threshold` (0.30), *or* it has a keyword hit whose per-term stemmed coverage ≥ 0.5 (computed in Postgres so "return" matches "returns"). This is what lets the system say "I couldn't find that" instead of passing the nearest-but-irrelevant text to the model.
5. **Injection quarantine**: chunks matching instruction-injection patterns are dropped and logged (heuristic, drops the whole chunk).
6. **Optional rerank** (`rerank_enabled`): BM25 over the candidates (no model download) or a cross-encoder (needs Hugging Face; untested here).
7. **Near-duplicate removal** (Jaccard ≥ 0.85), then **context budget**: at most `final_context_size` chunks (5) and `max_context_tokens` (3000).

**Multi-topic questions.** The classifier may return `sub_queries` (up to 3) when a message asks about different topics. Each is retrieved separately and the results are interleaved, so every topic gets its best chunk before anyone gets a second. This was added on measured evidence: on the Acme document, a combined question such as "How long does standard shipping take and what is the return window?" retrieved only one of the two sections (or nothing at default thresholds), because per-chunk term coverage is diluted by the other topic. Thresholds were deliberately **not** lowered. The measurement used the offline lexical embedder; real semantic embeddings were not available in the build sandbox, so their effect is unmeasured.

**Chunking by section.** Every heading starts a new chunk. Plain-text files get conservative heading detection (short, unpunctuated line at a paragraph start followed by content; `**Bold**` lines). Before this, a short `.txt` policy became one chunk with no section, so returns, shipping and warranty reached the model as one block.

Every stage's effect is returned in `diagnostics`, and **Knowledge base → Test retrieval** shows it, so tuning is evidence-based.

## Agent graph (LangGraph)

```
classify_query ─► retrieve_context ─► retrieve_knowledge ─► evaluate_retrieval ─► generate_answer ─► validate_answer ─► decide_response
      │                                                            │                                                       ▲
      └── human request / sensitive / business rule ───────────────┴── no usable evidence ─────────────────────────────────┘
```

* **classify_query**: deterministic rules first (explicit requests for a human, sensitive topics, configured business keywords, "yes" after an escalation offer), then a structured LLM JSON classification for the rest (smalltalk, in-scope, out-of-scope).
* **retrieve_context**: trims history (last 8 messages / ~1200 tokens, plus a short "earlier topic" anchor) so long chats don't blow the context window.
* **retrieve_knowledge / evaluate_retrieval**: run the retriever on the (history-aware) query and decide whether the evidence is usable. No usable evidence skips generation entirely.
* **generate_answer**: the model returns structured **claims**, not free text: `{text, sources, basis: stated|derived}` per claim, plus `not_specified` (what the documents do not say, with an offer of human help). The prompt tells it to keep related policies separate and never to turn one policy into a conclusion about another. Invalid JSON gets one repair attempt. A plain-text answer with `[n]` markers is still accepted and parsed into claims.
* **validate_answer** (claim by claim, deterministic): (1) every claim cites a retrieved passage; (2) **anchoring**: the claim must be supported by *one sentence* (or two adjacent prose sentences) of a cited passage, with the section heading counted as context, so facts cannot be stitched together from different bullets, sections or documents; (3) every figure in the claim appears in that sentence or in the customer's question; (4) a "stated" claim and its sentence agree on negation; (5) a bare heading is not a claim; (6) the "not specified" note may contain no figures. Claims marked `derived` additionally need a **second strict model call** to confirm them (`explicit` or `entailed`); with `CLAIM_VERIFICATION=false` they are never delivered.
* **Regeneration**: if any claim fails, the agent regenerates once (`MAX_GENERATION_ATTEMPTS`, default 2) with the rejection reasons in the prompt. Still failing means the honest fallback, counted as a failed attempt.
* **decide_response**: delivers the answer only if validation passed. The answer text is *composed by the backend from the passing claims*, with `[n]` markers numbered by first appearance, so a malformed marker (for example `**[1]**`) cannot reach the customer. An answer that ends with "not specified, want a human?" arms the same "yes means hand over" behaviour as a plain no-answer. First failure to answer: fallback plus an offer. Immediate escalation for human requests, sensitive topics and business rules, and after `max_failed_attempts` (default 2) *consecutive* failures. A successful answer resets the counter.

**Why sentence-level anchoring.** The failure that motivated it: "liquid damage is not covered by the warranty" and "refunds are processed in 5-7 days" are both true, but "you cannot get a refund for liquid damage" is stated nowhere. Pooling words across the answer and the cited text (the earlier check) accepts it. No single sentence contains both ideas, so the new check rejects it, even when the whole document is one chunk (there is a test for that).

**Limits.** Anchoring is lexical. A faithful paraphrase that shares few words with its sentence is rejected (the model is then asked to use the document's wording). A claim can still be wrong in ways word overlap cannot see, which is why `derived` claims get the model-based check. Nothing here replaces human review of high-stakes policy text.

Citations are built from the chunks actually retrieved and cited. Each carries `highlights`: the exact supporting sentence(s), shown marked in the source dialog. A source is listed only if it really supports the claim.

**Confidence indicators** shown to admins are diagnostics (chunks used, top vector similarity, top keyword coverage, and the individual validation checks),
not a probability. The UI states this. There is no calibrated "confidence %".

## Conversations and escalation

Conversations and messages persist with per-message metadata (route, retrieved chunk ids, validation outcome, latency, tokens).
Escalation creates an `Escalation` (`pending → in_review → resolved`) with a reason. While a conversation is escalated the bot stays
silent and the customer sees "awaiting a person". Admins reply from the dashboard; the customer's page polls every 5 s while escalated and shows the reply.
A resolved conversation reopens if the customer writes again. Nothing is emailed or sent to an outside ticket system.

## Security

* Passwords hashed with bcrypt (10–72 byte rule enforced); JWT (HS256) bearer tokens; production mode refuses the default `APP_SECRET`.
* All admin routes depend on `require_admin`; customer routes only expose public fields; citation previews only for chunks cited in that conversation.
* Upload validation (type, size, magic bytes, DOCX zip-bomb guard), sanitised filenames, parameterised SQL, escaped LIKE patterns.
* CORS from configuration; rate limits on chat and login (in-memory, per process: development-grade).
* Logging redacts Groq-style API keys, bearer tokens and `password=` values (pattern-based; it does not scrub personal data inside message text). API keys are server-side only.
* Prompt-injection: layered defences (quarantine, escaping, instruction hierarchy, output validation). Not a guarantee.

## Design decisions and trade-offs

| Decision | Why | Cost |
|---|---|---|
| Postgres for vectors + FTS + app data | One system to run; transactional deletes; hybrid search in SQL | Not built for billions of vectors |
| RRF instead of weighted score blending | No cross-scale calibration | Ignores score magnitude |
| Validate before delivering | Blocks forged citations and unsupported numbers | No streaming; heuristic, not entailment |
| Deterministic rules before LLM routing | Predictable, testable escalation | English-only patterns |
| Sync stack | Simpler code and tests | Lower concurrency ceiling than async |

## Upgrade paths

* **Streaming**: stream the *retrieval and "thinking" status* first, then deliver the validated answer; or validate incrementally per sentence and retract on failure.
* **Durable ingestion**: move background tasks to a queue (Celery/RQ/Arq) so restarts don't strand documents.
* **Rate limiting**: Redis-backed limiter or a gateway.
* **Multilingual**: a multilingual embedding model plus per-language FTS configuration.
* **Customer identity**: signed customer tokens in place of the conversation UUID.
