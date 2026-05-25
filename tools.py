# tools.py — replace the old Voyage imports with this

from dotenv import load_dotenv
load_dotenv()

import os
from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# --- Load Embeddings (local, no API key needed) ---
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# --- Load Vector Store ---
vectorstore = FAISS.load_local(
    "tenncare_vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)

# --- Tool 1: Policy Search ---
@tool
def search_tenncare_policy(query: str) -> str:
    """
    Searches TennCare policy documents for
    relevant eligibility rules and income limits.
    Use this to find specific policy sections.
    
    Args:
        query: Natural language policy question
        
    Returns:
        Relevant policy chunks with source citations
    """
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )
    
    docs = retriever.invoke(query)
    
    if not docs:
        return "No relevant policy sections found."
    
    # Format results with citations
    results = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown")
        results.append(
            f"[SOURCE: {source}]\n{doc.page_content}"
        )
    
    return "\n\n---\n\n".join(results)


# --- Tool 2: Income Calculator ---
@tool
def calculate_magi_eligibility(
    gross_monthly_income: float,
    household_size: int,
    applicant_category: str
) -> str:
    """
    Calculates whether applicant income falls
    within TennCare MAGI eligibility thresholds.
    
    TennCare MAGI thresholds (2024):
    - Parents/Caretakers: 105% FPL
    - Pregnant Women:     195% FPL
    - Children 0-18:      250% FPL
    
    Args:
        gross_monthly_income: Monthly income in dollars
        household_size: Number of people in household
        applicant_category: parent/pregnant/child
        
    Returns:
        Eligibility calculation with threshold details
    """
    
    # 2024 Federal Poverty Level monthly figures
    # Base + per-person increment
    FPL_BASE = 1255.00       # 1 person household
    FPL_INCREMENT = 442.00   # Each additional person
    
    # Calculate monthly FPL for household
    monthly_fpl = (
        FPL_BASE + 
        (FPL_INCREMENT * (household_size - 1))
    )
    
    # TennCare income thresholds by category
    THRESHOLDS = {
        "parent":   1.05,   # 105% FPL
        "pregnant": 1.95,   # 195% FPL
        "child":    2.50,   # 250% FPL
    }
    
    category = applicant_category.lower()
    
    if category not in THRESHOLDS:
        return (
            f"Unknown category: {applicant_category}. "
            f"Must be: parent, pregnant, or child."
        )
    
    threshold_pct = THRESHOLDS[category]
    income_limit = monthly_fpl * threshold_pct
    is_eligible = gross_monthly_income <= income_limit
    
    return f"""
MAGI INCOME CALCULATION
-----------------------
Household Size:     {household_size}
Applicant Category: {applicant_category}
Monthly FPL:        ${monthly_fpl:,.2f}
Income Threshold:   {int(threshold_pct * 100)}% FPL
Income Limit:       ${income_limit:,.2f}/month
Applicant Income:   ${gross_monthly_income:,.2f}/month
Income Gap:         ${income_limit - gross_monthly_income:,.2f}

RESULT: {"✓ INCOME ELIGIBLE" if is_eligible else "✗ INCOME EXCEEDS LIMIT"}
"""


# --- Tool 3: Category Identifier ---
@tool
def identify_eligibility_category(
    age: int,
    is_pregnant: bool,
    is_parent: bool
) -> str:
    """
    Identifies the correct TennCare eligibility
    category for an applicant based on demographics.
    
    Args:
        age: Applicant age in years
        is_pregnant: Whether applicant is pregnant
        is_parent: Whether applicant is parent/caretaker
        
    Returns:
        Recommended eligibility category with reasoning
    """
    
    if is_pregnant:
        return (
            "Category: PREGNANT WOMAN\n"
            "Income threshold: 195% FPL\n"
            "Reason: Pregnancy takes priority "
            "over other categories for higher "
            "income threshold."
        )
    
    if age < 19:
        return (
            "Category: CHILD\n"
            "Income threshold: 250% FPL\n"
            "Reason: Applicant under age 19 "
            "qualifies under children's category."
        )
    
    if is_parent:
        return (
            "Category: PARENT/CARETAKER\n"
            "Income threshold: 105% FPL\n"
            "Reason: Adult parent or caretaker "
            "of minor child."
        )
    
    return (
        "Category: UNDETERMINED\n"
        "Reason: Does not clearly fit parent, "
        "pregnant, or child categories. "
        "May need manual review for ABD or "
        "Institutional eligibility."
    )


# --- Export all tools ---
TENNCARE_TOOLS = [
    search_tenncare_policy,
    calculate_magi_eligibility,
    identify_eligibility_category
]