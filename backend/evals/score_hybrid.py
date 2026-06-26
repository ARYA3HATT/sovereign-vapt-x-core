import os
import json
import logging
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_core.documents import Document

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def run_hybrid_evaluation():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    chroma_db_tight_dir = os.path.join(base_dir, 'chroma_db_tight')
    dataset_path = os.path.join(base_dir, 'backend', 'evals', 'synthetic_dataset.json')
    
    logger.info(f"Loading synthetic dataset from {dataset_path}")
    with open(dataset_path, 'r', encoding='utf-8') as f:
        synthetic_dataset = json.load(f)
        
    logger.info("Initializing Dense Embeddings: all-MiniLM-L6-v2")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    logger.info("Loading Tight Chroma DB as Dense Retriever...")
    vectorstore = Chroma(persist_directory=chroma_db_tight_dir, embedding_function=embeddings)
    
    # Extract all original chunk documents from ChromaDB
    collection = vectorstore._collection
    results = collection.get(include=['documents', 'metadatas'])
    
    docs = []
    for i, txt in enumerate(results['documents']):
        docs.append(Document(page_content=txt, metadata=results['metadatas'][i]))
        
    logger.info(f"Loaded {len(docs)} documents for Sparse BM25 Retriever")
    
    # Sparse Retriever setup
    bm25_retriever = BM25Retriever.from_documents(docs)
    bm25_retriever.k = 3
    
    # Dense Retriever setup
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    # Ensemble setup
    logger.info("Initializing EnsembleRetriever (weights 0.5/0.5)")
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=[0.5, 0.5]
    )
    
    hits = 0
    total = len(synthetic_dataset)
    
    logger.info(f"Starting Ensemble Hit Rate@3 Evaluation on {total} questions...")
    print("\n" + "="*50)
    
    for idx, test_case in enumerate(synthetic_dataset):
        query = test_case["question"]
        target = test_case["target_content"]
        
        # Fetch combined results
        retrieved_docs = ensemble_retriever.invoke(query)
        
        # Enforce HitRate@3 by checking only the top 3 ensemble results
        top_3_docs = retrieved_docs[:3]
        
        is_hit = False
        target_lower = target.lower()
        
        for doc in top_3_docs:
            if target_lower in doc.page_content.lower():
                is_hit = True
                break
                
        if is_hit:
            hits += 1
            print(f"[{idx+1:02d}/{total:02d}] Result: HIT")
        else:
            print(f"[{idx+1:02d}/{total:02d}] Result: MISS")
            
    print("="*50 + "\n")
    
    hit_rate = (hits / total) * 100
    logger.info(f"FINAL HYBRID ENSEMBLE SCORE (Hit Rate@3): {hit_rate:.2f}% ({hits}/{total})\n")

if __name__ == "__main__":
    run_hybrid_evaluation()
