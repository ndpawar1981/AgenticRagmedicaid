# ingest.py
import os
import json
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

# --- Configuration ---
PDF_DIR = "tenncare_pdfs"        # Drop your PDFs here
VECTORSTORE_DIR = "tenncare_vectorstore"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 100

from dotenv import load_dotenv
load_dotenv()



embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)
# --- PDF Loader ---
def load_pdfs(pdf_dir: str) -> list:
    """
    Loads all PDFs from directory.
    Preserves filename as source metadata.
    """
    documents = []
    pdf_path = Path(pdf_dir)
    
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF directory '{pdf_dir}' not found. "
            f"Create it and add TennCare PDFs."
        )
    
    pdf_files = list(pdf_path.glob("*.pdf"))
    
    if not pdf_files:
        raise ValueError(
            f"No PDFs found in '{pdf_dir}'. "
            f"Download TennCare manuals from tn.gov first."
        )
    
    print(f"Found {len(pdf_files)} PDF(s) to ingest:")
    
    for pdf_file in pdf_files:
        print(f"  Loading: {pdf_file.name}")
        loader = PyPDFLoader(str(pdf_file))
        docs = loader.load()
        
        # Enrich metadata for each page
        for doc in docs:
            doc.metadata["source"] = pdf_file.name
            doc.metadata["manual"] = pdf_file.stem
            # Page number already set by PyPDFLoader
            # as doc.metadata["page"]
        
        documents.extend(docs)
        print(f"  → {len(docs)} pages loaded")
    
    print(f"\nTotal pages loaded: {len(documents)}")
    return documents


# --- Text Splitter ---
def chunk_documents(documents: list) -> list:
    """
    Splits documents into chunks.
    Preserves metadata through splitting.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,       # was 1000 — too large
        chunk_overlap=50,     # was 200
        separators=[
            "\n\n\n",         # section breaks first
            "\n\n",           # paragraph breaks
            "\n",             # line breaks
            ". ",             # sentences last
        ]
    )
    
    chunks = splitter.split_documents(documents)
    
    for i, chunk in enumerate(chunks):
        # Filter out noise chunks — version history,
        # headers, page numbers, empty content
        chunk.metadata["chunk_id"] = i
        chunk.metadata["source"] = (
            f"{chunk.metadata.get('manual', 'Unknown')} "
            f"p.{chunk.metadata.get('page', '?')}"
        )
    
    # Filter out low-value chunks
    filtered = [
        c for c in chunks
        if len(c.page_content.strip()) > 100
        and "Version History" not in c.page_content
        and "Revision Date" not in c.page_content
        and "Reviser" not in c.page_content
    ]
    
    print(f"Total chunks created: {len(chunks)}")
    print(f"After filtering noise: {len(filtered)}")
    return filtered


# --- Vector Store Builder ---
def build_vectorstore(chunks: list) -> FAISS:
    """
    Embeds chunks and builds FAISS vector store.
    Saves locally for reuse.
    """
    print(f"\nBuilding vector store...")
    print(f"Embedding {len(chunks)} chunks...")
    print("(This takes 2-3 minutes on first run)\n")
    
    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )
    
    # Save locally so you don't re-embed every run
    vectorstore.save_local(VECTORSTORE_DIR)
    print(f"Vector store saved to: {VECTORSTORE_DIR}/")
    
    return vectorstore


# --- Validation ---
def validate_vectorstore(vectorstore: FAISS):
    """
    Quick sanity check — run a test query
    to confirm retrieval works before demo.
    """
    print("\nValidating vector store...")
    
    test_queries = [
        "income limit family of three TennCare",
        "eligibility requirements pregnant woman",
        "MAGI calculation household income"
    ]
    
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 2}
    )
    
    for query in test_queries:
        results = retriever.invoke(query)
        print(f"\nQuery: '{query}'")
        print(f"  → {len(results)} chunks retrieved")
        for r in results:
            print(f"     Source: {r.metadata['source']}")
            print(f"     Preview: {r.page_content[:100]}...")


# --- Main Ingestion Pipeline ---
def ingest():
    print("="*60)
    print("TENNCARE RAG INGESTION PIPELINE")
    print("="*60)
    
    # Check if vector store already exists
    if Path(VECTORSTORE_DIR).exists():
        print(f"\nVector store already exists at "
              f"'{VECTORSTORE_DIR}/'")
        response = input("Rebuild? (y/n): ").strip().lower()
        if response != "y":
            print("Using existing vector store.")
            vectorstore = FAISS.load_local(
                VECTORSTORE_DIR,
                embeddings,
                allow_dangerous_deserialization=True
            )
            validate_vectorstore(vectorstore)
            return
    
    # Run full pipeline
    documents = load_pdfs(PDF_DIR)
    chunks = chunk_documents(documents)
    vectorstore = build_vectorstore(chunks)
    validate_vectorstore(vectorstore)
    
    print("\n" + "="*60)
    print("INGESTION COMPLETE")
    print("Run: python demo.py to start the agent")
    print("="*60)


if __name__ == "__main__":
    ingest()