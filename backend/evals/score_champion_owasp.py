import os
import time
import json
import logging
import numpy as np
import shutil

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.stores import InMemoryStore
from langchain_classic.retrievers.parent_document_retriever import ParentDocumentRetriever

from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors.cross_encoder_rerank import CrossEncoderReranker
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever

logging.basicConfig(level=logging.WARNING)

def run_champion_owasp():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    dataset_path = os.path.join(base_dir, 'backend', 'evals', 'synthetic_dataset_50.json')
    db_dir = os.path.join(base_dir, 'chroma_db_owasp_only')
    
    # 1. Load the same 35-query set
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)[:35]
        
    print("==================================================")
    print("Evaluating: Champion Architecture on chroma_db_owasp_only")
    print("==================================================")

    # 2. To avoid duplicate child chunks across runs, we will clean the DB dir first
    if os.path.exists(db_dir):
        print("Clearing existing chroma_db_owasp_only to re-ingest with ParentDocument mappings...")
        shutil.rmtree(db_dir)

    print("Initializing Embedding Model: all-MiniLM-L6-v2")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory=db_dir, embedding_function=embeddings)
    store = InMemoryStore()

    # Champion Config
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)

    base_retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
        search_kwargs={"k": 15}
    )

    # Ingestion (OWASP only)
    docs_dir = os.path.join(base_dir, 'backend', 'docs', 'owasp_top10_2025')
    print(f"Loading OWASP documents from {docs_dir}...")
    loader = DirectoryLoader(docs_dir, glob="**/*.md", loader_cls=TextLoader)
    owasp_documents = loader.load()
    base_retriever.add_documents(owasp_documents, ids=None)
    
    print(f"Total parent documents ingested: {len(list(store.yield_keys()))}")
    print(f"Total child chunks in vectorstore: {vectorstore._collection.count()}")

    print("Initializing Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2")
    cross_encoder_model = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    compressor = CrossEncoderReranker(model=cross_encoder_model, top_n=3)

    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever
    )

    hr1_hits = 0
    hr3_hits = 0
    rr_list = []
    
    total_queries = len(dataset)
    for idx, test_case in enumerate(dataset):
        query = test_case["question"]
        target = test_case["target_content"].lower()
        
        docs = compression_retriever.invoke(query)
        
        hr1_hit = False
        hr3_hit = False
        rr = 0.0
        
        relevance_array = []
        for i, doc in enumerate(docs[:3]):
            content_lower = doc.page_content.lower()
            metadata_str_lower = json.dumps(doc.metadata).lower()
            
            if target in content_lower or target in metadata_str_lower:
                relevance_array.append(1)
            else:
                relevance_array.append(0)
                
        if len(relevance_array) > 0 and relevance_array[0] == 1:
            hr1_hit = True
            hr1_hits += 1
            
        if 1 in relevance_array:
            hr3_hit = True
            hr3_hits += 1
            first_hit_idx = relevance_array.index(1)
            rr = 1.0 / (first_hit_idx + 1)
            
        rr_list.append(rr)
        
        print(f"  [{idx+1:02d}/{total_queries:02d}] HR@1: {int(hr1_hit)} | HR@3: {int(hr3_hit)} | RR: {rr:.2f}")

    hr1 = (hr1_hits / total_queries) * 100
    hr3 = (hr3_hits / total_queries) * 100
    mrr = np.mean(rr_list)

    print("\n" + "="*70)
    print("CHAMPION ARCHITECTURE ON OWASP ONLY - RESULTS")
    print("="*70)
    print(f"Total Queries: {total_queries}")
    print(f"Hit Rate@1:    {hr1:.2f}%")
    print(f"Hit Rate@3:    {hr3:.2f}%")
    print(f"MRR:           {mrr:.4f}")
    print("--------------------------------------------------")
    print("BASELINE COMPARISON (Raw Dense - all-MiniLM-L6-v2)")
    print("Hit Rate@1:    25.70%")
    print("Hit Rate@3:    31.40%")
    
    delta_hr1 = hr1 - 25.7
    delta_hr3 = hr3 - 31.4
    print("--------------------------------------------------")
    print(f"HR@1 Impact:   {'+' if delta_hr1 >= 0 else ''}{delta_hr1:.2f}%")
    print(f"HR@3 Impact:   {'+' if delta_hr3 >= 0 else ''}{delta_hr3:.2f}%")
    print("="*70 + "\n")

if __name__ == "__main__":
    run_champion_owasp()
