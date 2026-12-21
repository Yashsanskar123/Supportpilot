"""Stages 2-4: conversation context, knowledge retrieval, retrieval relevance check."""

from __future__ import annotations

from app.agents.context import trim_history
from app.rag.queries import deterministic_queries, search_many
from app.agents.nodes.common import trace
from app.agents.state import AgentDeps, AgentState
from app.rag.hybrid_search import HybridRetriever


def make_retrieve_context(deps: AgentDeps):
    def retrieve_context(state: AgentState) -> dict:
        return {
            "conversation_history": trim_history(state.get("conversation_history", [])),
            "trace": trace(state, "retrieve_context"),
        }

    return retrieve_context


def make_retrieve_knowledge(deps: AgentDeps):
    retriever = HybridRetriever(deps.db, deps.embedder, document_ids=deps.document_ids)

    def retrieve_knowledge(state: AgentState) -> dict:
        main = state.get("standalone_query") or state["user_query"]
        sub_queries = list(state.get("sub_queries") or [])
        # The model tends to rewrite each part as keywords ("return window duration"), drifting from the document's
        # own words and failing the relevance gate, and it does not always split a message at all. So the parts of
        # the customer's own message (each sentence, each question clause) are searched too.
        own_parts = deterministic_queries(state["user_query"])
        if sub_queries:
            known = {q.lower() for q in sub_queries}
            sub_queries += [q for q in own_parts if q.lower() not in known]
        elif own_parts:
            sub_queries = [main] + [q for q in own_parts if q.lower() != main.lower()]  # the whole message stays in the mix
        if not sub_queries:
            result = retriever.retrieve(main, deps.retrieval_config)
            return {
                "retrieved_chunks": result.chunks,
                "retrieval_diagnostics": {**result.diagnostics,
                                          "searches": [{"query": main, "found": len(result.chunks), "reason": result.diagnostics.get("reason")}]},
                "trace": trace(state, "retrieve_knowledge"),
            }
        # A question about several topics is searched topic by topic. One combined query dilutes every
        # chunk's term coverage (each section matches only its own half of the question) and can retrieve nothing.
        cfg = deps.retrieval_config
        merged, per_query = search_many(retriever, sub_queries, cfg)
        diagnostics = {
            "reason": None if merged else per_query[0][1].diagnostics.get("reason", "no_relevant_chunks"),
            "sub_queries": [
                {"query": q, "chunks": [str(c.chunk_id) for c in res.chunks], "diagnostics": res.diagnostics}
                for q, res in per_query
            ],
            "searches": [{"query": q, "found": len(res.chunks), "reason": res.diagnostics.get("reason")} for q, res in per_query],
        }
        return {
            "retrieved_chunks": merged,
            "retrieval_diagnostics": diagnostics,
            "trace": trace(state, f"retrieve_knowledge:{len(sub_queries)}_sub_queries"),
        }

    return retrieve_knowledge


def make_evaluate_retrieval(deps: AgentDeps):
    def evaluate_retrieval(state: AgentState) -> dict:
        chunks = state.get("retrieved_chunks", [])
        sims = [c.vector_similarity for c in chunks if c.vector_similarity is not None]
        relevance = {
            "sufficient": bool(chunks),
            "reason": "relevant evidence found" if chunks else state.get("retrieval_diagnostics", {}).get("reason", "no_relevant_chunks"),
            "n_chunks": len(chunks),
            "top_vector_similarity": round(max(sims), 4) if sims else None,
            "top_keyword_coverage": round(max((c.keyword_coverage for c in chunks), default=0.0), 4),
            "per_chunk": [
                {
                    "chunk_id": str(c.chunk_id),
                    "document": c.document_name,
                    "vector_similarity": None if c.vector_similarity is None else round(c.vector_similarity, 4),
                    "keyword_coverage": round(c.keyword_coverage, 4),
                }
                for c in chunks
            ],
        }
        return {"relevance_results": relevance, "trace": trace(state, f"evaluate_retrieval:{relevance['sufficient']}")}

    return evaluate_retrieval
