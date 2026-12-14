"""LangGraph workflow.

    START -> classify_query --(question)--> retrieve_context -> retrieve_knowledge -> evaluate_retrieval
                  |                                                                      |
                  | (human_request | sensitive | smalltalk |                  sufficient? |
                  |  out_of_scope | needs_clarification)                                  v
                  +---------------------------------------------------------> generate_answer
                                                                                       |
                         decide_response  <---- validate_answer <---- (can answer) ----+
                              |  ^  |  (draft rejected, attempts left: back to generate_answer with reasons)
                              |  +--+------------------------------- (cannot answer / clarify)
                              v
                             END          (decide_response also performs response delivery)

Routing is conditional so cheap cases (explicit human requests, greetings) never touch retrieval,
and an unsupported draft can never reach the customer: only ``decide_response`` writes
``final_response``, and it requires a passed validation to deliver an answer.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.agents.nodes.classify import make_classify_query
from app.agents.nodes.decide import make_decide_response
from app.agents.nodes.generate import make_generate_answer
from app.agents.nodes.retrieve import make_evaluate_retrieval, make_retrieve_context, make_retrieve_knowledge
from app.agents.nodes.validate import make_validate_answer
from app.agents.state import AgentDeps, AgentState
from app.core.config import get_settings


def route_after_classify(state: AgentState) -> str:
    return "retrieve_context" if state.get("classified_intent") == "question" else "decide_response"


def route_after_retrieval(state: AgentState) -> str:
    return "generate_answer" if state.get("relevance_results", {}).get("sufficient") else "decide_response"


def route_after_generation(state: AgentState) -> str:
    flags = state.get("draft_flags", {})
    has_content = bool(state.get("draft_claims") or state.get("generated_answer"))
    if flags.get("needs_clarification") or not flags.get("can_answer") or not has_content:
        return "decide_response"
    return "validate_answer"


def route_after_validation(state: AgentState, max_attempts: int) -> str:
    """A rejected draft gets another attempt with the fact-checker's reasons; then it is given up on."""
    validation = state.get("validation") or {}
    if not validation.get("passed") and int(state.get("generation_attempts", 1)) < max_attempts:
        return "generate_answer"
    return "decide_response"


def build_graph(deps: AgentDeps):
    g = StateGraph(AgentState)
    g.add_node("classify_query", make_classify_query(deps))
    g.add_node("retrieve_context", make_retrieve_context(deps))
    g.add_node("retrieve_knowledge", make_retrieve_knowledge(deps))
    g.add_node("evaluate_retrieval", make_evaluate_retrieval(deps))
    g.add_node("generate_answer", make_generate_answer(deps))
    g.add_node("validate_answer", make_validate_answer(deps))
    g.add_node("decide_response", make_decide_response(deps))

    g.add_edge(START, "classify_query")
    g.add_conditional_edges(
        "classify_query", route_after_classify, {"retrieve_context": "retrieve_context", "decide_response": "decide_response"}
    )
    g.add_edge("retrieve_context", "retrieve_knowledge")
    g.add_edge("retrieve_knowledge", "evaluate_retrieval")
    g.add_conditional_edges(
        "evaluate_retrieval", route_after_retrieval, {"generate_answer": "generate_answer", "decide_response": "decide_response"}
    )
    g.add_conditional_edges(
        "generate_answer", route_after_generation, {"validate_answer": "validate_answer", "decide_response": "decide_response"}
    )
    max_attempts = max(1, get_settings().max_generation_attempts)
    g.add_conditional_edges(
        "validate_answer",
        lambda state: route_after_validation(state, max_attempts),
        {"generate_answer": "generate_answer", "decide_response": "decide_response"},
    )
    g.add_edge("decide_response", END)
    return g.compile()


def run_agent(deps: AgentDeps, initial_state: AgentState) -> AgentState:
    return build_graph(deps).invoke(initial_state)
