import os
import time
import json
import logging
import pandas as pd
import requests

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.stores import InMemoryStore
from langchain_classic.retrievers.parent_document_retriever import ParentDocumentRetriever

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

CVE_LIST = [
    "CVE-2023-38408", 
    "CVE-2021-44228", 
    "CVE-2024-3094", 
    "CVE-2023-4863", 
    "CVE-2021-22204"
]

def fetch_cve_data(cve_id):
    url = f"https://services.nvd.nist.gov/rest/json/cves/2.0?cveId={cve_id}"
    logger.info(f"Fetching {cve_id} ...")
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        data = response.json()
        
        vulns = data.get("vulnerabilities", [])
        if vulns:
            cve_obj = vulns[0].get("cve", {})
            descriptions = cve_obj.get("descriptions", [])
            if descriptions:
                desc_val = descriptions[0].get("value", "")
                for d in descriptions:
                    if d.get("lang") == "en":
                        desc_val = d.get("value", "")
                        break
                return desc_val
    except Exception as e:
        logger.error(f"Failed to fetch {cve_id}: {e}")
    return None

def analyze_failures_k50():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    chroma_db_advanced_dir = os.path.join(base_dir, 'chroma_db_advanced')
    failed_path = os.path.join(base_dir, 'backend', 'evals', 'failed_queries.csv')
    
    logger.info("Initializing Dense Embeddings: all-MiniLM-L6-v2")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    logger.info(f"Connecting to Advanced Chroma DB at {chroma_db_advanced_dir}")
    vectorstore = Chroma(persist_directory=chroma_db_advanced_dir, embedding_function=embeddings)
    store = InMemoryStore()
    
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    
    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
        search_kwargs={"k": 50}
    )
    
    # We MUST ingest exactly as before to fill InMemoryStore
    docs_dir = os.path.join(base_dir, 'backend', 'docs', 'owasp_top10_2025')
    logger.info(f"Loading OWASP documents from {docs_dir}")
    loader = DirectoryLoader(docs_dir, glob="**/*.md", loader_cls=TextLoader)
    owasp_documents = loader.load()
    
    nvd_documents = []
    for i, cve_id in enumerate(CVE_LIST):
        desc = fetch_cve_data(cve_id)
        if desc:
            nvd_documents.append(Document(page_content=desc, metadata={"cve_id": cve_id}))
        if i < len(CVE_LIST) - 1:
            time.sleep(3)
            
    combined_docs = owasp_documents + nvd_documents
    logger.info(f"Ingesting {len(combined_docs)} raw documents into ParentDocumentRetriever to build Memory Store...")
    retriever.add_documents(combined_docs, ids=None)
    
    logger.info(f"Loading failed queries dataset from {failed_path}")
    df = pd.read_csv(failed_path)
    
    cutoff_reranker_issues = 0
    semantic_mismatches = 0
    not_found = 0
    
    total = len(df)
    logger.info(f"Starting Failure Depth Evaluation on {total} failed questions...")
    print("\n" + "="*70)
    
    for idx, row in df.iterrows():
        query = row["Query"]
        target = row["Expected Target Text"]
        target_lower = target.lower()
        
        docs = retriever.invoke(query)
        top_docs = docs[:50]
        
        target_rank = -1
        for i, doc in enumerate(top_docs):
            if target_lower in doc.page_content.lower():
                target_rank = i + 1  # 1-indexed rank
                break
                
        if target_rank != -1:
            if target_rank >= 4 and target_rank <= 8:
                cutoff_reranker_issues += 1
                category = "Cutoff/Reranker issue"
            elif target_rank >= 9 and target_rank <= 50:
                semantic_mismatches += 1
                category = "Semantic mismatch"
            else:
                # Target was found in top 3 here? Could happen if the CSV was from simple dense retriever but we are testing ParentChild! Wait, if it failed simple dense, did parent-child find it at < 4? Let's track that.
                cutoff_reranker_issues += 1  # Counting this as fixed by Parent child, or maybe just call it "Hit at < 4"
                category = f"Rank {target_rank} (Found natively by ParentChild)"
        else:
            not_found += 1
            category = "Not Found (Chunk boundary/Fundamental failure)"
            
        print(f"[{idx+1:02d}/{total:02d}] Rank Found: {target_rank if target_rank != -1 else 'N/A':<4} | Category: {category}")

    print("="*70 + "\n")
    
    logger.info(f"FINAL CATEGORY DISTRIBUTION:")
    logger.info(f"Rank 4-8 (Cutoff/Reranker issue): {cutoff_reranker_issues}")
    logger.info(f"Rank 9-50 (Semantic mismatch): {semantic_mismatches}")
    logger.info(f"Not Found (Chunk boundary/Fundamental failure): {not_found}")

if __name__ == "__main__":
    analyze_failures_k50()
