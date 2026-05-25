from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, END
import operator

# This is the "memory" — shared state across all nodes
class TennCareState(TypedDict):
    # Input from user
    applicant_query: str

    query_type: str
    
    # Applicant facts extracted from query
    household_size: int
    gross_monthly_income: float
    applicant_category: str  # e.g. "parent", "pregnant", "child"
    
    # Retrieved policy chunks from vector store
    policy_chunks: List[str]
    
    # Reasoning trace — accumulates across nodes
    reasoning_steps: Annotated[List[str], operator.add]
    
    # Final output
    eligibility_determination: str
    cited_policy_sections: List[str]