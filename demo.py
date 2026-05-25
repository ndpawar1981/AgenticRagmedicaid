# demo.py
from graph import tenncare_graph
from state import TennCareState

def run_demo(query: str):
    print("\n" + "="*60)
    print("TENNCARE ELIGIBILITY AGENT")
    print("="*60)
    print(f"\nQUERY: {query}\n")
    
    initial_state: TennCareState = {
        "applicant_query": query,
        "query_type": "",
        "household_size": 0,
        "gross_monthly_income": 0.0,
        "applicant_category": None,
        "policy_chunks": [],
        "reasoning_steps": [],
        "eligibility_determination": "",
        "cited_policy_sections": []
    }
    
    print("AGENT REASONING TRACE:")
    print("-"*60)
    
    # Initialize final_state with defaults
    # so missing keys never cause KeyError
    final_state = dict(initial_state)
    
    for step in tenncare_graph.stream(initial_state):
        node_name = list(step.keys())[0]
        state_update = step[node_name]
        
        print(f"\n[NODE]: {node_name}")
        
        if "reasoning_steps" in state_update:
            for r in state_update["reasoning_steps"]:
                print(f"  → {r}")
        
        # Merge update into final_state
        # Handle reasoning_steps specially — append not overwrite
        for key, value in state_update.items():
            if key == "reasoning_steps":
                final_state["reasoning_steps"].extend(value)
            else:
                final_state[key] = value
    
    # Print final output
    print("\n" + "="*60)
    print("ELIGIBILITY DETERMINATION")
    print("="*60)
    print(final_state["eligibility_determination"])
    
    print("\n" + "="*60)
    print("POLICY SECTIONS CITED")
    print("="*60)
    for section in final_state["cited_policy_sections"]:
        print(f"  • {section}")
    
    print("\n" + "="*60)
    print("FULL REASONING CHAIN")
    print("="*60)
    for i, step in enumerate(final_state["reasoning_steps"], 1):
        print(f"  {i}. {step}")

# --- Test Queries for Interview Demo ---
TEST_QUERIES = [
    # Happy path - clear eligible case
    ("What is the income standard for the Caretaker Relative MAGI category?"),
    
    # Borderline case
    ("A grandmother earns $2,050/month and cares for her 8-year-old grandson. She claims $450/year in student loan interest. Is she eligible?"),
    
    # Insufficient info - triggers fallback
    ("Is there a resource test for the Caretaker Relative MAGI category?"),

    ("Can a stepparent qualify as a caretaker relative?"),

    ("Does the dependent child need to be eligible for TennCare for the caretaker relative to qualify?")

]

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Accept query from command line
        query = " ".join(sys.argv[1:])
        run_demo(query)
    else:
        # Run all test queries
        print("Running demo test queries...\n")
        for query in TEST_QUERIES:
            run_demo(query)
            input("\nPress Enter for next query...")