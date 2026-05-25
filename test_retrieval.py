# test_retrieval.py
from dotenv import load_dotenv
load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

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
    search_kwargs={"k": 6}
)

queries = [
    "Caretaker Relative income standard FPL",
    "grandmother caretaker eligibility income limit",
    "parent household income test limit budget",
]

for q in queries:
    print(f"\nQuery: {q}")
    print("-"*40)
    docs = retriever.invoke(q)
    for doc in docs:
        print(f"  Source: {doc.metadata.get('source')}")
        print(f"  Preview: {doc.page_content[:100]}")