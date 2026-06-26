import os
import json
import logging
import pandas as pd
import numpy as np
from sklearn.metrics import ndcg_score
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def run_evaluation_master():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    chroma_db_tight_dir = os.path.join(base_dir, 'chroma_db_tight')
    dataset_path = os.path.join(base_dir, 'backend', 'evals', 'synthetic_dataset_50.json')
    fails_path = os.path.join(base_dir, 'backend', 'evals', 'failed_queries.csv')
    
    logger.info(f"Loading synthetic dataset from {dataset_path}")
    with open(dataset_path, 'r', encoding='utf-8') as f:
        synthetic_dataset = json.load(f)
        
    logger.info("Initializing Dense Embeddings: all-MiniLM-L6-v2")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    logger.info("Loading Tight Chroma DB as Dense Retriever...")
    vectorstore = Chroma(persist_directory=chroma_db_tight_dir, embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    hits = 0
    total = len(synthetic_dataset)
    
    rr_list = []
    ndcg_list = []
    failed_queries = []
    
    logger.info(f"Starting Rigid Metrics Evaluation on {total} questions...")
    print("\n" + "="*70)
    
    for idx, test_case in enumerate(synthetic_dataset):
        query = test_case["question"]
        target = test_case["target_content"]
        target_lower = target.lower()
        
        docs = retriever.invoke(query)
        # Always fetch 3, but just to be safe
        top_3_docs = docs[:3]
        
        relevance_array = []
        doc_texts = []
        for doc in top_3_docs:
            doc_texts.append(doc.page_content)
            if target_lower in doc.page_content.lower():
                relevance_array.append(1)
            else:
                relevance_array.append(0)
                
        # Pad if less than 3 returned
        while len(relevance_array) < 3:
            relevance_array.append(0)
            doc_texts.append("")
            
        hit_rate = 1 if 1 in relevance_array else 0
        hits += hit_rate
        
        # Calculate RR
        rr = 0.0
        if hit_rate == 1:
            first_hit_idx = relevance_array.index(1)
            rr = 1.0 / (first_hit_idx + 1)
        rr_list.append(rr)
        
        # Calculate NDCG@3
        # True relevance is relevance_array
        # The scores assigned by the system (the ranking) is [3, 2, 1] so rank 1 gets highest score
        # Note: if the true relevance has no 1s, ndcg is 0
        if hit_rate == 0:
            ndcg = 0.0
        else:
            y_true = np.asarray([relevance_array])
            y_score = np.asarray([[3, 2, 1]])
            ndcg = ndcg_score(y_true, y_score, k=3)
        ndcg_list.append(ndcg)
        
        if hit_rate == 0:
            failed_queries.append({
                "Query": query,
                "Expected Target Text": target,
                "Chunk_1": doc_texts[0],
                "Chunk_2": doc_texts[1],
                "Chunk_3": doc_texts[2]
            })
            
        print(f"[{idx+1:02d}/{total:02d}] Hit: {hit_rate} | RR: {rr:.2f} | NDCG: {ndcg:.2f}")

    print("="*70 + "\n")
    
    final_hit_rate = (hits / total) * 100
    mrr = np.mean(rr_list)
    avg_ndcg = np.mean(ndcg_list)
    
    logger.info(f"FINAL HIT RATE@3: {final_hit_rate:.2f}%")
    logger.info(f"FINAL MRR:        {mrr:.4f}")
    logger.info(f"FINAL NDCG@3:     {avg_ndcg:.4f}")
    
    if failed_queries:
        df = pd.DataFrame(failed_queries)
        df.to_csv(fails_path, index=False)
        logger.info(f"Exported {len(failed_queries)} failed queries to {fails_path}")

if __name__ == "__main__":
    run_evaluation_master()
