import os
from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

DOCS_DIR = "./docs"
DB_DIR = "../chroma_db_advanced"

def main():
    print(f"[*] Scanning {DOCS_DIR} for raw OWASP data...")
    if not os.path.exists(DOCS_DIR):
        print(f"[!] Error: {DOCS_DIR} folder not found.")
        return

    # Load documents (Handles .txt, .md, etc.)
    print("[*] Loading documents...")
    loader = DirectoryLoader(DOCS_DIR, show_progress=True)
    docs = loader.load()
    
    if not docs:
        print("[!] No documents found in docs/ folder.")
        return
        
    print(f"[*] Loaded {len(docs)} documents. Chunking at 400/50...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    print(f"[*] Generated {len(chunks)} technical chunks.")

    print("[*] Generating all-MiniLM-L6-v2 embeddings (utilizing Apple Silicon M4)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    print(f"[*] Building clean ChromaDB vault at {DB_DIR}...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    print("[*] SUCCESS: Clean baseline restored. You are ready to evaluate.")

if __name__ == "__main__":
    main()
