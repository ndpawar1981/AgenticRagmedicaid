# graph.py
from langgraph.graph import StateGraph, END
from state import TennCareState
from nodes import (
    classify_query,
    extract_applicant_info,
    retrieve_policy,
    compress_chunks,
    reason_eligibility,
    answer_policy_question
)

def route_by_query_type(state: TennCareState) -> str:
    """Route based on query classification."""
    return state.get("query_type", "eligibility")

def should_continue(state: TennCareState) -> str:
    """Check if eligibility query has enough info."""
    household = state.get("household_size")
    income = state.get("gross_monthly_income")
    category = state.get("applicant_category")
    
    if not household or not income or not category:
        return "insufficient_info"
    return "continue"

def handle_insufficient_info(state: TennCareState) -> dict:
    return {
        "eligibility_determination": (
            "Unable to determine eligibility. "
            "Please provide: household size, "
            "gross monthly income, and applicant "
            "category (parent/pregnant/child)."
        ),
        "reasoning_steps": [
            "Terminated early: insufficient applicant info."
        ]
    }

def build_graph():
    graph = StateGraph(TennCareState)
    
    # Register all nodes
    graph.add_node("classify_query", classify_query)
    graph.add_node("extract_applicant_info", extract_applicant_info)
    graph.add_node("retrieve_policy", retrieve_policy)
    graph.add_node("compress_chunks", compress_chunks)
    graph.add_node("reason_eligibility", reason_eligibility)
    graph.add_node("handle_insufficient_info", handle_insufficient_info)
    graph.add_node("answer_policy_question", answer_policy_question)
    
    # Entry point is now the classifier
    graph.set_entry_point("classify_query")
    
    # Route after classification
    graph.add_conditional_edges(
        "classify_query",
        route_by_query_type,
        {
            "eligibility": "extract_applicant_info",
            "policy": "answer_policy_question"
        }
    )
    
    # Eligibility path
    graph.add_conditional_edges(
        "extract_applicant_info",
        should_continue,
        {
            "continue": "retrieve_policy",
            "insufficient_info": "handle_insufficient_info"
        }
    )
    
    graph.add_edge("retrieve_policy", "compress_chunks")  # ← NEW
    graph.add_edge("compress_chunks", "reason_eligibility")  # ← UPDATED
    
    # Terminal nodes
    graph.add_edge("reason_eligibility", END)
    graph.add_edge("handle_insufficient_info", END)
    graph.add_edge("answer_policy_question", END)
    
    return graph.compile()

tenncare_graph = build_graph()