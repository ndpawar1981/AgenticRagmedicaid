# TennCare Agentic RAG

Agentic RAG system for TennCare Medicaid eligibility 
determination using LangGraph, FAISS, BM25, CrossEncoder 
re-ranking, and contextual compression.

## Architecture Query → classify → extract → retrieve → compress → reason
↓
FAISS k=20
+ BM25 ensemble
+ CrossEncoder rerank
+ Claude compression ## Setup

```bash
conda create -n tenncare_rag python=3.11
conda activate tenncare_rag
pip install -r requirements.txt
cp .env.example .env  # add your API keys
python scrape_pdfs.py  # download TennCare PDFs
python ingest.py       # build vector store
python demo.py         # run the agent
```

## Branches
- `main` — LangGraph orchestration pipeline
- `feat/react-agent` — ReAct tool-calling agent

## Data Source
TennCare Families and Children Policy Manual
https://www.tn.gov/tenncare/policy-guidelines/eligibility-policy/families-and-children-manual.html
