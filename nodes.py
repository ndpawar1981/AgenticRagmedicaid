# nodes.py
from dotenv import load_dotenv
load_dotenv()

import os
import json
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from tools import TENNCARE_TOOLS
from state import TennCareState
# Add this import at top of nodes.py
from sentence_transformers import CrossEncoder


# Load once at module level — not inside the function
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    max_length=512
)

llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    temperature=0
)

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

vectorstore = FAISS.load_local(
    "tenncare_vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}
)


def classify_query(state: TennCareState) -> dict:
    prompt = ChatPromptTemplate.from_template("""
    Classify this TennCare query into exactly one type.
    
    "eligibility": The query is about a SPECIFIC PERSON
    with income, household size, or personal circumstances.
    Requires calculation or determination for an individual.
    
    Examples of eligibility:
    - "A mother earning $2,200 with 2 kids, is she eligible?"
    - "John earns $1,500 a month, does he qualify?"
    - "A pregnant woman with household of 3 earning $3,000"
    
    "policy": The query asks about RULES, DEFINITIONS,
    REQUIREMENTS, or HOW THE PROGRAM WORKS in general.
    No specific person with income/household facts.
    
    Examples of policy:
    - "Can a stepparent qualify as a caretaker relative?"
    - "What is the income standard for Caretaker MAGI?"
    - "Is there a resource test?"
    - "Does the child need to be eligible?"
    - "What relatives can be caretakers?"
    - "How is income calculated?"
    
    Key rule: If there are NO specific dollar amounts
    or household numbers in the query → always "policy"
    
    Return ONLY one word: eligibility or policy
    
    Query: {query}
    """)
    
    chain = prompt | llm
    result = chain.invoke({"query": state["applicant_query"]})
    
    if isinstance(result.content, list):
        raw = result.content[0].get("text", "").strip().lower()
    else:
        raw = result.content.strip().lower()
    
    # Hard rule — no numbers means policy
    import re
    has_numbers = bool(
        re.search(r'\$[\d,]+|\d+\s*(dollar|month|year|person|child|people)', 
        state["applicant_query"].lower())
    )
    
    if not has_numbers:
        query_type = "policy"
    else:
        query_type = "policy" if "policy" in raw else "eligibility"
    
    return {
        "query_type": query_type,
        "reasoning_steps": [
            f"Query classified as: {query_type} "
            f"(has_numbers={has_numbers})"
        ]
    }


def answer_policy_question(state: TennCareState) -> dict:
    """
    Directly answers policy questions without
    needing applicant facts.
    """
    prompt = ChatPromptTemplate.from_template("""
    You are a TennCare policy expert.
    Answer this policy question using ONLY the 
    policy sections provided below.
    Be specific and cite the exact section.
    
    Question: {query}
    
    Policy Sections:
    {policy_chunks}
    """)
    
    # Retrieve relevant chunks first
    retrieval_query = state["applicant_query"]
    docs = retriever.invoke(retrieval_query)
    
    # Deduplicate chunks by content
    chunks = []
    sources = []
    seen_sources = set()
    
    for doc in docs:
        content = doc.page_content
        source = doc.metadata.get("source", "Unknown")
        
        if content[:100] not in seen_sources:
            seen_sources.add(content[:100])
            chunks.append(content)
            sources.append(source)
    
    formatted_chunks = "\n\n".join([
        f"[Section {i+1}]:\n{chunk}"
        for i, chunk in enumerate(chunks)
    ])
    
    chain = prompt | llm
    result = chain.invoke({
        "query": state["applicant_query"],
        "policy_chunks": formatted_chunks
    })
    
    if isinstance(result.content, list):
        answer = result.content[0].get("text", "")
    else:
        answer = result.content
    
    return {
        "eligibility_determination": answer,
        "policy_chunks": chunks,
        "cited_policy_sections": sources,
        "reasoning_steps": [
            f"Policy question answered using "
            f"{len(chunks)} retrieved sections."
        ]
    }
# --- Node 1: Extract Applicant Info ---
# nodes.py — fix extract_applicant_info
def extract_applicant_info(state: TennCareState) -> dict:
    prompt = ChatPromptTemplate.from_template("""
    Extract information from this TennCare eligibility query.
    Return ONLY raw JSON, no markdown, no backticks.
    
    Rules:
    - household_size = total number of people including applicant
      (e.g. "mother with 2 children" = 3)
    - gross_monthly_income = monthly dollar amount as float
      (e.g. "$2,200 per month" = 2200.0)
    - applicant_category = one of: parent, pregnant, child
    
    Query: {query}
    
    Return exactly this structure:
    {{"household_size": 3, "gross_monthly_income": 2200.0, "applicant_category": "parent"}}
    """)
    
    chain = prompt | llm
    result = chain.invoke({"query": state["applicant_query"]})
    
    # Extract text from Claude response
    if isinstance(result.content, list):
        raw_text = result.content[0].get("text", "")
    else:
        raw_text = result.content
    
    raw_text = raw_text.strip()
    raw_text = raw_text.replace("```json", "").replace("```", "").strip()
    
    extracted = json.loads(raw_text)
    
    # Explicit type casting — never trust LLM types
    household_size = int(extracted.get("household_size") or 0)
    gross_income = float(extracted.get("gross_monthly_income") or 0.0)
    category = extracted.get("applicant_category")
    
    return {
        "household_size": household_size,
        "gross_monthly_income": gross_income,
        "applicant_category": category,
        "reasoning_steps": [
            f"Extracted: {category}, "
            f"household {household_size}, "
            f"income ${gross_income}/month"
        ]
    }

# --- Node 2: Retrieve Policy ---
def retrieve_policy(state: TennCareState) -> dict:
    
    # Step 1: LLM generates retrieval query
    query_prompt = ChatPromptTemplate.from_template("""
    Generate a concise TennCare Medicaid policy search query
    using official TennCare terminology.
    Return ONLY the search query, nothing else.
    
    Applicant facts:
    - Category: {applicant_category}
    - Household Size: {household_size}
    - Income: ${gross_monthly_income}/month
    """)
    
    chain = query_prompt | llm
    result = chain.invoke({
        "applicant_category": state["applicant_category"],
        "household_size": state["household_size"],
        "gross_monthly_income": state["gross_monthly_income"]
    })
    
    if isinstance(result.content, list):
        retrieval_query = result.content[0].get("text", "").strip()
    else:
        retrieval_query = result.content.strip()
    
    # Step 2: Fetch wide net from FAISS — k=20
    wide_retriever = vectorstore.as_retriever(
        search_kwargs={"k": 20}
    )
    all_docs = wide_retriever.invoke(retrieval_query)
    
    # Step 3: Deduplicate by content
    seen = set()
    unique_docs = []
    for doc in all_docs:
        key = doc.page_content[:100]
        if key not in seen:
            seen.add(key)
            unique_docs.append(doc)
    
    # Step 4: Re-rank using cross-encoder
    # Cross-encoder reads query + chunk together
    # much more accurate than cosine similarity
    pairs = [
        [retrieval_query, doc.page_content]
        for doc in unique_docs
    ]
    
    scores = reranker.predict(pairs)
    
    # Step 5: Sort by re-ranker score descending
    scored_docs = sorted(
        zip(scores, unique_docs),
        key=lambda x: x[0],
        reverse=True
    )
    
    # Step 6: Take top 5 after re-ranking
    top_docs = scored_docs[:5]
    
    chunks = []
    sources = []
    rerank_trace = []
    for score, doc in top_docs:
        chunks.append(doc.page_content)
        source = doc.metadata.get("source", "Unknown")
        sources.append(source)
        rerank_trace.append(
            f"score={score:.3f} source={source}"
        )

    return {
        "policy_chunks": chunks,
        "cited_policy_sections": sources,
        "reasoning_steps": [
            f"LLM query: '{retrieval_query}'",
            f"FAISS candidates: {len(unique_docs)}",
            f"Re-ranked to top 5:",
            *[f"  {r}" for r in rerank_trace]
        ]
    }
# --- Node 3: Reason Eligibility ---
def reason_eligibility(state: TennCareState) -> dict:
    prompt = ChatPromptTemplate.from_template("""
    You are a TennCare eligibility specialist.
    Use ONLY the policy sections below. Do not use outside knowledge.
    
    APPLICANT FACTS:
    - Category: {applicant_category}
    - Household Size: {household_size} people
    - Gross Monthly Income: ${gross_monthly_income}/month
    
    POLICY SECTIONS:
    {policy_chunks}
    
    STEP BY STEP INSTRUCTIONS:
    1. Find the income limit (FPL%) for {applicant_category} category
    2. Find the dollar amount for household size {household_size}
    3. Apply the MAGI 5% FPL deduction if applicable
    4. Compare ${gross_monthly_income} to the final income limit
    5. State ELIGIBLE or NOT ELIGIBLE
    6. Cite the exact policy section for each step
    
    If income limit for this household size is not in the 
    policy sections, use this formula:
    Base FPL for household of {household_size} x income threshold % 
    = income limit. Then subtract 5% FPL disregard.
    
    Do not say information is missing. Reason through it.
    """)
    
    formatted_chunks = "\n\n".join([
        f"[Section {i+1}]:\n{chunk}"
        for i, chunk in enumerate(state["policy_chunks"])
    ])
    
    chain = prompt | llm
    result = chain.invoke({
        "applicant_category": state["applicant_category"],
        "household_size": state["household_size"],
        "gross_monthly_income": state["gross_monthly_income"],
        "policy_chunks": formatted_chunks
    })
    
    if isinstance(result.content, list):
        determination = result.content[0].get("text", "")
    else:
        determination = result.content
    
    return {
        "eligibility_determination": determination,
        "reasoning_steps": [
            f"Reasoning complete. Applied "
            f"{len(state['policy_chunks'])} policy sections "
            f"to applicant profile."
        ]
    }

# Remove this import entirely:
# from langchain_community.document_compressors import LLMChainExtractor

# Replace compress_chunks with a prompt-based compressor
# using your existing llm — no external dependency needed

def compress_chunks(state: TennCareState) -> dict:
    """
    Compresses chunks using Claude directly.
    Extracts only sentences relevant to the query.
    """
    
    if not state["policy_chunks"]:
        return {
            "reasoning_steps": ["Compression: no chunks to compress"]
        }
    
    before_chars = sum(len(c) for c in state["policy_chunks"])
    #print(f"\n  [COMPRESS] Before: {before_chars} chars")
    
    compress_prompt = ChatPromptTemplate.from_template("""
    Extract ONLY the sentences from the text below that are 
    directly relevant to answering this query.
    Remove everything else. Return only the relevant text.
    If nothing is relevant return: NO_RELEVANT_CONTENT
    
    Query: {query}
    
    Text:
    {chunk}
    """)
    
    compressed_chunks = []
    compressed_sources = []
    chain = compress_prompt | llm
    
    for chunk, source in zip(
        state["policy_chunks"],
        state["cited_policy_sections"]
    ):
        result = chain.invoke({
            "query": state["applicant_query"],
            "chunk": chunk
        })
        
        if isinstance(result.content, list):
            text = result.content[0].get("text", "").strip()
        else:
            text = result.content.strip()
        
        # Only keep if relevant content found
        if text and text != "NO_RELEVANT_CONTENT":
            compressed_chunks.append(text)
            compressed_sources.append(source)
    
    # Fallback — keep originals if everything filtered out
    if not compressed_chunks:
        #print("  [COMPRESS] Over-filtered — keeping originals")
        return {
            "reasoning_steps": [
                "Compression: kept originals — nothing survived filter"
            ]
        }
    
    after_chars = sum(len(c) for c in compressed_chunks)
    reduction = round((1 - after_chars / before_chars) * 100)
    
    #print(f"  [COMPRESS] After: {after_chars} chars")
    #print(f"  [COMPRESS] Noise removed: {reduction}%")
    
    return {
        "policy_chunks": compressed_chunks,
        "cited_policy_sections": compressed_sources,
        "reasoning_steps": [
            f"Compressed {len(state['policy_chunks'])} chunks → "
            f"{len(compressed_chunks)} passages, "
            f"{reduction}% noise removed"
        ]
    }