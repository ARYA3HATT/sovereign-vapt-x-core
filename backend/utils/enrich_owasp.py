import os
import time

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

try:
    from langchain_ollama import ChatOllama
except ImportError:
    from langchain_community.chat_models import ChatOllama


PROMPT_TEMPLATE = (
    "Document Context: {source} | Chunk Text: {chunk} | "
    "Write exactly 2 sentences situating this chunk in the broader cybersecurity document. "
    "Output ONLY the 2 sentences."
)


def _is_owasp_source(source: str) -> bool:
    if not source:
        return False

    source_l = source.lower()
    return (
        "owasp" in source_l
        or "top10" in source_l
        or "top_10" in source_l
        or "top-10" in source_l
    )


def enrich_owasp() -> None:
    start_time = time.time()

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    chroma_db_dir = os.path.join(base_dir, "chroma_db")

    print("Initializing ChatOllama (llama3, temperature=0)...")
    llm = ChatOllama(model="llama3", temperature=0)

    print("Connecting to local Chroma DB with all-MiniLM-L6-v2 embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory=chroma_db_dir, embedding_function=embeddings)

    print("Fetching all chunks from Chroma DB...")
    all_docs = vectorstore.get(include=["documents", "metadatas"])
    ids = all_docs.get("ids", [])
    docs = all_docs.get("documents", [])
    metas = all_docs.get("metadatas", [])

    owasp_ids = []
    enriched_docs = []

    print("Filtering OWASP Top 10 chunks and generating contextual enrichment...")
    for doc_id, chunk, metadata in zip(ids, docs, metas):
        metadata = metadata or {}
        source = metadata.get("source", "")

        if not _is_owasp_source(source):
            continue

        prompt = PROMPT_TEMPLATE.format(source=source, chunk=chunk)
        response = llm.invoke(prompt)
        context = response.content.strip() if hasattr(response, "content") else str(response).strip()

        enriched_text = f"{context}\n\n{chunk}"
        owasp_ids.append(doc_id)
        enriched_docs.append(Document(page_content=enriched_text, metadata=metadata))

    if owasp_ids:
        print(f"Updating {len(owasp_ids)} OWASP chunks in Chroma DB...")
        vectorstore.update_documents(ids=owasp_ids, documents=enriched_docs)
        print("Database update complete.")
    else:
        print("No OWASP Top 10 chunks matched the metadata source filter.")

    elapsed = time.time() - start_time
    print(f"Total execution time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    enrich_owasp()
