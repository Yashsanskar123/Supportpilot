# SupportPilot

An AI customer-support assistant that answers **only from your own documents**, cites the passages it used,
admits when it doesn't know, and hands the conversation to a person when it should.

Built as a portfolio-grade reference for: hybrid RAG (pgvector + PostgreSQL full-text + rank fusion), a
stateful LangGraph agent with answer validation, persistent conversations, an in-app human-escalation
workflow, an evaluation framework, and a React admin dashboard + customer chat.

```
Customer chat ─┐                         ┌─ PostgreSQL 16 + pgvector
               ├─► FastAPI ─► services ──┤    documents · chunks(vector + tsvector) · conversations
Admin console ─┘      │                  └─ messages · escalations · settings · eval_runs
                      ├─► LangGraph agent: classify → retrieve → check → generate → validate → decide
                      ├─► Hybrid retrieval: vector + keyword → RRF → threshold → [rerank] → dedupe → budget
                      └─► Providers: LLM (Groq | Ollama) · Embeddings (Sentence Transformers)
```

## What works, and how it was checked

Read this before relying on anything. "Verified" means I ran it in the build sandbox.

| Area | Status |
|---|---|
| Backend test suite (133 tests: parsing, chunking, retrieval, citations, validation, agent routing, unanswerable questions, escalation, API, persistence, evaluation) | **Verified**, passes against real PostgreSQL 16 + pgvector 0.8.0 with a mock LLM (no network, no cost) |
| Alembic migration: upgrade → downgrade → upgrade, and model/migration drift check | **Verified** |
| API startup under uvicorn, login, upload → index, chat, escalation, evaluation runs | **Verified** end to end over HTTP |
| Frontend type-check and production build | **Verified** |
| Browser walkthrough of chat, source preview, dashboard, escalation reply/resolve | **Verified** manually in headless Chromium (screenshots reviewed). The frontend has **no automated tests**. |
| Groq provider | **Partly verified.** The real HTTP client code ran against a local OpenAI-compatible *stub* server. It has **not** been called against Groq itself (no network access or key in the sandbox). |
| Real semantic embeddings (Sentence Transformers) and the cross-encoder reranker | **Not verified.** Hugging Face was unreachable in the sandbox. Tests and the demo used a deterministic *lexical* hash embedder. Numbers from it say nothing about semantic retrieval quality. |
| Ollama provider | **Not verified** (no Ollama server available). Implemented against its documented `/api/chat` API. |
| Docker images / `docker compose up` | **Not verified** (no Docker daemon). `docker compose config` validates; images were never built. Verify with the steps below. |
| Answer quality with a real LLM | **Not measured.** The evaluation framework exists to measure it; no real-model run has been performed. |

## Quick start (Docker)

```bash
cp .env.example .env
# edit .env: set APP_SECRET, ADMIN_PASSWORD and GROQ_API_KEY (or LLM_PROVIDER=ollama)
docker compose -f infra/docker-compose.yml --env-file .env up --build
```

* Customer chat: http://localhost:8080  ·  Dashboard: http://localhost:8080/login  ·  API docs: http://localhost:8000/docs
* The first start downloads the embedding model (~90 MB) into a volume. Migrations run automatically.
* Local LLM instead of Groq: add `--profile ollama`, set `LLM_PROVIDER=ollama` and `OLLAMA_BASE_URL=http://ollama:11434`, then `docker compose -f infra/docker-compose.yml exec ollama ollama pull llama3.1:8b`.

## Running without Docker

Prerequisites: Python 3.11, Node 20+, PostgreSQL 15+ **with the pgvector extension** (`CREATE EXTENSION vector` must be permitted).

```bash
# 1. database
createdb supportpilot && createdb supportpilot_test
cp .env.example .env            # then edit it

# 2. backend
cd backend
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: avoids the large CUDA build
pip install -r requirements.txt
alembic upgrade head            # creates the schema (and the vector extension)
python -m app.cli create-admin --email you@example.com      # or set ADMIN_PASSWORD in .env
uvicorn app.main:app --reload --port 8000

# 3. frontend (new terminal)
cd frontend && npm install && npm run dev      # http://localhost:5173, proxies /api to :8000
```

Then: sign in at `/login` → **Knowledge base** → upload documents → open `/` and ask a question.

## Tests

```bash
cd backend
# needs the test database to exist and pgvector to be available; the suite recreates its schema
TEST_DATABASE_URL=postgresql+psycopg://user:pass@localhost:5432/supportpilot_test pytest
```

No external calls are made: the LLM is a scripted mock and embeddings are the offline hash embedder.
**The suite drops and recreates the `public` schema of `TEST_DATABASE_URL`. Never point it at a real database.**

```bash
cd frontend && npm run build     # type-check + production build
```

## Evaluation

```bash
cd backend
python -m app.evaluation.cli --seed-docs --retrieval-only   # retrieval metrics only: no LLM, no cost
python -m app.evaluation.cli --seed-docs                    # full run: calls your configured LLM (16 questions)
python -m app.evaluation.cli --judge                        # adds an LLM groundedness judge
```

The dashboard's **Evaluation** page shows "hasn't been run yet" until a run exists. See [docs/evaluation.md](docs/evaluation.md)
for what each metric means and how to build your own dataset. `--seed-docs` adds the sample documents to your
knowledge base; delete them afterwards if you don't want customers to see answers from them.

## Configuration

Everything is environment-driven; see [.env.example](.env.example). Highlights: `LLM_PROVIDER` (`groq`|`ollama`),
`EMBEDDING_PROVIDER`, chunk size/overlap, retrieval defaults. Business-facing settings (assistant name,
instructions, messages, retrieval tuning, escalation phrases) are edited in **Assistant** and stored in the database.
API keys never reach the browser.

## Documentation

* [Architecture](docs/architecture.md): retrieval and ranking, agent graph, validation, security, decisions
* [API reference](docs/api.md)
* [Evaluation guide](docs/evaluation.md)

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `extension "vector" is not available` | Install pgvector for your Postgres version (or use the `pgvector/pgvector:pg16` image). |
| `relation "users" does not exist` / startup logs "bootstrap failed" | Run `alembic upgrade head`. |
| Chat shows "GROQ_API_KEY is not set" / "rejected the API key" | Set `GROQ_API_KEY` in `.env`, restart the backend. Or `LLM_PROVIDER=ollama`. |
| "Ollama is not reachable" | Run `ollama serve`; check `OLLAMA_BASE_URL`; `ollama pull <OLLAMA_MODEL>`. From Docker use `http://host.docker.internal:11434`. |
| "Could not load embedding model" | The host can't reach huggingface.co. Allow it, pre-download the model, or use `EMBEDDING_PROVIDER=hash` for offline experiments (lexical only). |
| `expected 384 dimensions, not N` | `EMBEDDING_DIM` must match the model. Changing models needs a new migration and re-indexing. |
| Document stuck on "Uploaded/Processing" | The API restarted mid-index (background tasks aren't durable). Open it and press **Re-index**. |
| Browser shows CORS errors | Add the frontend origin to `CORS_ORIGINS`. With `npm run dev` the proxy avoids CORS entirely. |
| Everything answers "I couldn't find…" | Lower *Similarity threshold* in **Assistant**, and use **Knowledge base → Test retrieval** to see what is retrieved. |
| Login returns 429 | Rate limit (`RATE_LIMIT_LOGIN_PER_MINUTE`). Wait a minute. |
| Tests fail with connection errors | Create the test DB and set `TEST_DATABASE_URL` (see above). |

## Known limitations

* **Streaming is not implemented.** Replies arrive whole. This is deliberate: the validation step needs the complete answer before anything is shown to the customer. Upgrade path in the architecture doc.
* **Rate limiting is in-memory and per process** (development-grade). Use a shared store or gateway for multi-worker deployments.
* **No customer authentication.** A conversation's UUID is the capability token. There is one admin role.
* **Ingestion runs in the API process** via background tasks (no durable queue). No OCR: scanned PDFs yield no text and are reported as such.
* **English-centric retrieval.** Full-text search uses the PostgreSQL `english` configuration and the default embedding model is English. Other languages mostly rely on the vector side; sensitive-topic and human-request rules are English patterns.
* **Heading detection in plain text is heuristic.** A short unpunctuated line at the start of a paragraph is treated as a heading; an unusual layout may be split in odd places (only chunk boundaries and labels are affected).
* **Answer validation is heuristic** (per-claim sentence anchoring, figures, negation, plus a model-based check for inferred claims). It blocks forged citations, unsupported numbers and cross-policy conclusions; it cannot prove every sentence is entailed, and strict anchoring can reject a faithful paraphrase (the model is asked to retry in the document's wording). Token counts used for chunking are an approximation, not the LLM tokenizer.
* **Log redaction is pattern-based** (Groq-style keys, bearer tokens, `password=` values). It does not scrub emails or phone numbers that appear in message text.
* **Prompt-injection defences are layered, not absolute**: pattern quarantine (which drops the *whole* chunk), delimited and escaped evidence, an instruction hierarchy, and output validation.
* The assistant has no tools and takes no external actions. Escalation is in-app only: no email or ticket is sent.
