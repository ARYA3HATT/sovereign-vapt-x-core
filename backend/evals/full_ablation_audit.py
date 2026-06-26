import os
import time
import json
import logging

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors.cross_encoder_rerank import CrossEncoderReranker
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever

logging.basicConfig(level=logging.WARNING)

def run_ablation_audit():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    dataset_path = os.path.join(base_dir, 'backend', 'evals', 'synthetic_dataset_50.json')
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)[:35] # using 35-query ground truth set
        
    databases = [
        {"name": "chroma_db_owasp_only", "dir": "chroma_db_owasp_only", "embed_model": "all-MiniLM-L6-v2"},
        {"name": "chroma_db_bge", "dir": "chroma_db_bge", "embed_model": "BAAI/bge-base-en-v1.5"},
        {"name": "chroma_db_cyber", "dir": "chroma_db_cyber", "embed_model": "jackaduma/SecBERT"},
    ]
    
    results = []
    
    print("Initializing Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2")
    cross_encoder_model = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    compressor = CrossEncoderReranker(model=cross_encoder_model, top_n=3)
    
    for db_info in databases:
        db_name = db_info["name"]
        embed_model_name = db_info["embed_model"]
        db_dir = os.path.join(base_dir, db_info["dir"])
        
        print(f"\n==================================================")
        print(f"Evaluating Database: {db_name}")
        print(f"Embedding Model: {embed_model_name}")
        print(f"==================================================")
        
        if not os.path.exists(db_dir):
            print(f"Directory {db_dir} not found. Skipping...")
            continue
            
        embeddings = HuggingFaceEmbeddings(model_name=embed_model_name)
        vectorstore = Chroma(persist_directory=db_dir, embedding_function=embeddings)
        
        try:
            total_chunks = vectorstore._collection.count()
        except:
            total_chunks = 0
            
        base_retriever = vectorstore.as_retriever(search_kwargs={"k": 15})
        
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=base_retriever
        )
        
        hr1_hits = 0
        hr3_hits = 0
        total_time = 0
        error_set = []
        
        total_queries = len(dataset)
        for idx, test_case in enumerate(dataset):
            query = test_case["question"]
            target = test_case["target_content"].lower()
            
            start_time = time.time()
            docs = compression_retriever.invoke(query)
            latency = time.time() - start_time
            total_time += latency
            
            hr1_hit = False
            hr3_hit = False
            
            if len(docs) > 0:
                content_lower = docs[0].page_content.lower()
                metadata_str_lower = json.dumps(docs[0].metadata).lower()
                if target in content_lower or target in metadata_str_lower:
                    hr1_hit = True
                    hr1_hits += 1
            
            for doc in docs[:3]:
                content_lower = doc.page_content.lower()
                metadata_str_lower = json.dumps(doc.metadata).lower()
                if target in content_lower or target in metadata_str_lower:
                    hr3_hit = True
                    hr3_hits += 1
                    break
                    
            if not hr3_hit:
                error_set.append(query)
                
            print(f"  [{idx+1:02d}/{total_queries:02d}] HR@1: {int(hr1_hit)} | HR@3: {int(hr3_hit)} | Lat: {latency:.2f}s")
            
        hr1 = (hr1_hits / total_queries) * 100
        hr3 = (hr3_hits / total_queries) * 100
        avg_latency = total_time / total_queries
        
        results.append([db_name, total_chunks, f"{hr1:.1f}%", f"{hr3:.1f}%", f"{avg_latency:.2f}s"])
        
        print(f"\n--- Error Set for {db_name} ---")
        for err_q in error_set:
            print(f"FAILED: {err_q}")
        print("--------------------------------\n")
        
    print("\n" + "="*80)
    print("FINAL COMPARISON TABLE")
    print("="*80)
    print(f"{'DB Name':<25} | {'Total Chunks':<12} | {'HR@1':<8} | {'HR@3':<8} | {'Avg Latency':<12}")
    print("-" * 80)
    for res in results:
        print(f"{res[0]:<25} | {res[1]:<12} | {res[2]:<8} | {res[3]:<8} | {res[4]:<12}")
    print("="*80 + "\n")

if __name__ == "__main__":
    run_ablation_audit()
