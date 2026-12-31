"""Admin utilities:  python -m app.cli create-admin --email you@example.com"""

from __future__ import annotations

import argparse
import getpass
import sys

from sqlalchemy import select

from app.core.security import hash_password
from app.db.database import get_sessionmaker
from app.db.models import User


def create_admin(email: str, password: str) -> int:
    if len(password) < 10 or len(password.encode()) > 72:
        print("Password must be 10-72 bytes long.", file=sys.stderr)
        return 1
    with get_sessionmaker()() as db:
        user = db.scalar(select(User).where(User.email == email.lower()))
        if user:
            user.password_hash = hash_password(password)
            user.token_version = (user.token_version or 0) + 1  # sign out any open sessions
            user.must_change_password = False
            user.is_active = True  # the way back in if every admin was deactivated
            print(f"Updated password for {email}")
        else:
            db.add(User(email=email.lower(), password_hash=hash_password(password), role="admin"))
            print(f"Created admin {email}")
        db.commit()
    return 0


def chunk_report(filename: str, finds: list[str]) -> int:
    """Shows how an uploaded document was chunked and how much of it the embedding model can read."""
    from app.core.config import get_settings
    from app.db.models import Chunk, Document
    from app.providers.embeddings import get_embedder
    from app.rag.diagnostics import analyze_chunks, format_report, retrieval_budget_warnings
    from app.services.settings_service import get_assistant_settings, get_retrieval_config

    with get_sessionmaker()() as db:
        doc = db.scalar(select(Document).where(Document.filename == filename))
        if doc is None:
            print(f"No document named {filename!r}. Upload it first and wait for status 'indexed'.", file=sys.stderr)
            return 1
        chunks = list(db.scalars(select(Chunk).where(Chunk.document_id == doc.id).order_by(Chunk.chunk_index)))
        row = get_assistant_settings(db)
        cfg = get_retrieval_config(row)
        print(format_report(analyze_chunks(chunks, get_embedder(), finds), name=filename))
        print("\nRetrieval settings in effect:")
        print(f"  passages per question: {cfg.final_context_size}   context budget: {cfg.max_context_tokens} tokens   "
              f"similarity threshold: {cfg.similarity_threshold}   chunk size: {get_settings().chunk_size_tokens} tokens")
        saved = {k: v for k, v in (row.retrieval or {}).items()}
        print(f"  saved on the dashboard's Assistant page (overrides .env): {saved or 'nothing'}")
        for warning in retrieval_budget_warnings(cfg, get_settings().chunk_size_tokens):
            print(f"  WARNING: {warning}")
    return 0


def retrieval_explain(question: str, filename: str | None, expect: list[str], limit: int) -> int:
    """For one question: every candidate, its ranks and scores, whether it passed the gate, and why it did or did not
    reach the model. ★ marks passages containing a phrase you expect to find."""
    from app.db.models import Document
    from app.providers.embeddings import get_embedder
    from app.rag.diagnostics import format_trace
    from app.rag.hybrid_search import HybridRetriever
    from app.services.settings_service import get_assistant_settings, get_retrieval_config

    with get_sessionmaker()() as db:
        ids = None
        if filename:
            ids = list(db.scalars(select(Document.id).where(Document.filename == filename)))
            if not ids:
                print(f"No document named {filename!r}.", file=sys.stderr)
                return 1
        cfg = get_retrieval_config(get_assistant_settings(db))
        result = HybridRetriever(db, get_embedder(), document_ids=ids).retrieve(question, cfg, trace=True)
        d = result.diagnostics
        print(f"Question: {question}\nSettings: {cfg.final_context_size} passages, {cfg.max_context_tokens} tokens, "
              f"threshold {cfg.similarity_threshold}, rerank={'off' if not cfg.rerank_enabled else cfg.reranker}"
              f"{f' (pool {cfg.rerank_pool}, admit score {cfg.rerank_admit_score})' if cfg.rerank_enabled and cfg.reranker == 'cross_encoder' else ''}")
        print(f"Search terms: {d.get('query_terms')}   candidates: vector {d.get('vector_candidates')}, keyword {d.get('keyword_candidates')}, "
              f"fused {d.get('fused_candidates')}   selected: {d.get('selected')}   admitted by reranker: {d.get('admitted_by_reranker', 0)}\n")
        print(format_trace(d.get("trace", []), cfg, expect, limit))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("create-admin")
    p.add_argument("--email", required=True)
    p.add_argument("--password", help="omit to be prompted")
    r = sub.add_parser("chunk-report", help="show how a document was chunked and how much the embedding model can read")
    r.add_argument("filename")
    r.add_argument("--find", action="append", default=[], metavar="TEXT", help="check where this phrase sits (repeatable)")
    x = sub.add_parser("retrieval-explain", help="show why each passage did or did not reach the model for one question")
    x.add_argument("question")
    x.add_argument("--doc", help="limit to this uploaded file name")
    x.add_argument("--expect", action="append", default=[], metavar="TEXT", help="mark passages containing this text (repeatable)")
    x.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()
    if args.cmd == "retrieval-explain":
        return retrieval_explain(args.question, args.doc, args.expect, args.limit)
    if args.cmd == "create-admin":
        return create_admin(args.email, args.password or getpass.getpass("Password: "))
    if args.cmd == "chunk-report":
        return chunk_report(args.filename, args.find)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
