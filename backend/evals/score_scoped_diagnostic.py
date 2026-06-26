import os
import json
import logging
import numpy as np
from sklearn.metrics import ndcg_score

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def run_scoped_diagnostic():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    chroma_db_scoped_dir = os.path.join(base_dir, 'chroma_db_owasp_only')
    dataset_path = os.path.join(base_dir, 'backend', 'evals', 'synthetic_dataset_50.json')
    
    # 1. Init Embeddings
    logger.info("Initializing Dense Embeddings: all-MiniLM-L6-v2")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 2. Targeted Ingestion (OWASP ONLY)
    docs_dir = os.path.join(base_dir, 'backend', 'docs', 'owasp_top10_2025')
    logger.info(f"Loading ONLY OWASP documents from {docs_dir}")
    loader = DirectoryLoader(docs_dir, glob="**/*.md", loader_cls=TextLoader)
    owasp_documents = loader.load()
    
    logger.info(f"Loaded {len(owasp_documents)} OWASP documents. Chunking at 400/50...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    chunked_docs = splitter.split_documents(owasp_documents)
    
    chunk_count = len(chunked_docs)
    logger.info(f"Target chunking complete. Total chunks: {chunk_count}")
    
    logger.info(f"Creating Scoped Chroma DB at {chroma_db_scoped_dir}")
    vectorstore = Chroma.from_documents(
        documents=chunked_docs, 
        embedding=embeddings, 
        persist_directory=chroma_db_scoped_dir
    )
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    # 3. Evaluation Loop
    logger.info(f"Loading synthetic dataset from {dataset_path}")
    with open(dataset_path, 'r', encoding='utf-8') as f:
        synthetic_dataset = json.load(f)
        
    hits = 0
    total = len(synthetic_dataset)
    rr_list = []
    ndcg_list = []
    
    logger.info(f"Starting Scoped Diagnostic Evaluation on {total} questions...")
    print("\n" + "="*70)
    
    for idx, test_case in enumerate(synthetic_dataset):
        query = test_case["question"]
        target = test_case["target_content"]
        target_lower = target.lower()
        
        docs = retriever.invoke(query)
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
    
    logger.info(f"FINAL CHUNK COUNT: {chunk_count}")
    logger.info(f"FINAL SCOPED HIT RATE@3: {final_hit_rate:.2f}%")
    logger.info(f"FINAL SCOPED MRR:        {mrr:.4f}")
    logger.info(f"FINAL SCOPED NDCG@3:     {avg_ndcg:.4f}")

if __name__ == "__main__":
    run_scoped_diagnostic()
