import os
import time
import requests
import json
import logging
import numpy as np
from sklearn.metrics import ndcg_score

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.stores import InMemoryStore
from langchain_classic.retrievers.parent_document_retriever import ParentDocumentRetriever

# Setup logging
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

def run_parent_child_evaluation():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    chroma_db_advanced_dir = os.path.join(base_dir, 'chroma_db_advanced')
    dataset_path = os.path.join(base_dir, 'backend', 'evals', 'synthetic_dataset_50.json')
    
    # Init Embeddings
    logger.info("Initializing Dense Embeddings: all-MiniLM-L6-v2")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Vectorstore
    logger.info(f"Loading/Creating Advanced Chroma DB at {chroma_db_advanced_dir}")
    vectorstore = Chroma(persist_directory=chroma_db_advanced_dir, embedding_function=embeddings)
    store = InMemoryStore()
    
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    
    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
        search_kwargs={"k": 3}
    )
    
    # 1. OWASP Ingestion
    docs_dir = os.path.join(base_dir, 'backend', 'docs', 'owasp_top10_2025')
    logger.info(f"Loading OWASP documents from {docs_dir}")
    loader = DirectoryLoader(docs_dir, glob="**/*.md", loader_cls=TextLoader)
    owasp_documents = loader.load()
    
    # 2. NVD Ingestion
    nvd_documents = []
    for i, cve_id in enumerate(CVE_LIST):
        desc = fetch_cve_data(cve_id)
        if desc:
            doc = Document(page_content=desc, metadata={"cve_id": cve_id})
            nvd_documents.append(doc)
            logger.info(f"Successfully fetched {cve_id}.")
        
        if i < len(CVE_LIST) - 1:
            time.sleep(3)
            
    combined_docs = owasp_documents + nvd_documents
    logger.info(f"Ingesting {len(combined_docs)} raw documents into ParentDocumentRetriever...")
    
    # This automatically splits into parents and children and saves to vectorstore
    retriever.add_documents(combined_docs, ids=None)
    logger.info("Ingestion complete.")
    
    # Evaluate
    logger.info(f"Loading synthetic dataset from {dataset_path}")
    with open(dataset_path, 'r', encoding='utf-8') as f:
        synthetic_dataset = json.load(f)
        
    hits = 0
    total = len(synthetic_dataset)
    rr_list = []
    ndcg_list = []
    
    logger.info(f"Starting Rigid Metrics Evaluation on {total} questions...")
    print("\n" + "="*70)
    
    for idx, test_case in enumerate(synthetic_dataset):
        query = test_case["question"]
        target = test_case["target_content"]
        target_lower = target.lower()
        
        docs = retriever.invoke(query)
        # Force top 3 slice just to be strictly 3 (though search_kwargs sets it)
        top_3_docs = docs[:3]
        
        relevance_array = []
        for doc in top_3_docs:
            if target_lower in doc.page_content.lower():
                relevance_array.append(1)
            else:
                relevance_array.append(0)
                
        # Pad if less than 3 returned
        while len(relevance_array) < 3:
            relevance_array.append(0)
            
        hit_rate = 1 if 1 in relevance_array else 0
        hits += hit_rate
        
        # Calculate RR
        rr = 0.0
        if hit_rate == 1:
            first_hit_idx = relevance_array.index(1)
            rr = 1.0 / (first_hit_idx + 1)
        rr_list.append(rr)
        
        # Calculate NDCG@3
        if hit_rate == 0:
            ndcg = 0.0
        else:
            y_true = np.asarray([relevance_array])
            y_score = np.asarray([[3, 2, 1]])
            ndcg = ndcg_score(y_true, y_score, k=3)
        ndcg_list.append(ndcg)
        
        print(f"[{idx+1:02d}/{total:02d}] Hit: {hit_rate} | RR: {rr:.2f} | NDCG: {ndcg:.2f}")

    print("="*70 + "\n")
    
    final_hit_rate = (hits / total) * 100
    mrr = np.mean(rr_list)
    avg_ndcg = np.mean(ndcg_list)
    
    logger.info(f"FINAL PARENT-CHILD HIT RATE@3: {final_hit_rate:.2f}%")
    logger.info(f"FINAL PARENT-CHILD MRR:        {mrr:.4f}")
    logger.info(f"FINAL PARENT-CHILD NDCG@3:     {avg_ndcg:.4f}")

if __name__ == "__main__":
    run_parent_child_evaluation()
