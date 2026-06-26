import os
import json
import logging
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def run_reranking_evaluation():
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
    
    collection = vectorstore._collection
    results = collection.get(include=['documents', 'metadatas'])
    
    docs = []
    for i, txt in enumerate(results['documents']):
        docs.append(Document(page_content=txt, metadata=results['metadatas'][i]))
        
    logger.info(f"Loaded {len(docs)} documents for Sparse BM25 Retriever")
    
    # Sparse Retriever setup (Broad Fetch k=15)
    bm25_retriever = BM25Retriever.from_documents(docs)
    bm25_retriever.k = 15
    
    # Dense Retriever setup (Broad Fetch k=15)
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 15})
    
    # Ensemble setup
    logger.info("Initializing Broad EnsembleRetriever (weights 0.5/0.5, k=15)")
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=[0.5, 0.5]
    )
    
    logger.info("Initializing Cross-Encoder Judge: cross-encoder/ms-marco-MiniLM-L-6-v2")
    cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    
    hits = 0
    total = len(synthetic_dataset)
    
    logger.info(f"Starting Re-Ranking Hit Rate@3 Evaluation on {total} questions...")
    print("\n" + "="*50)
    
    for idx, test_case in enumerate(synthetic_dataset):
        query = test_case["question"]
        target = test_case["target_content"]
        
        # Broad Fetch combined results
        retrieved_docs = ensemble_retriever.invoke(query)
        
        # Make sure we bound it to the available docs (up to 15 chunks)
        top_broad_docs = retrieved_docs[:15]
        
        # Prepare Cross-Encoder Payload Pairs
        pairs = [[query, doc.page_content] for doc in top_broad_docs]
        
        # Predict Relevance Scores
        scores = cross_encoder.predict(pairs)
        
        # Sort documents dynamically by score (descending)
        scored_docs = list(zip(scores, top_broad_docs))
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        
        # Pull strict Reranked Top 3
        top_3_reranked = [doc for score, doc in scored_docs[:3]]
        
        is_hit = False
        target_lower = target.lower()
        
        for doc in top_3_reranked:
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
    logger.info(f"FINAL RERANKED SCORE (Hit Rate@3): {hit_rate:.2f}% ({hits}/{total})\n")

if __name__ == "__main__":
    run_reranking_evaluation()
