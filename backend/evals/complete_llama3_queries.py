import os
import time
import json
import logging
import pandas as pd

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.retrievers.parent_document_retriever import ParentDocumentRetriever
from langchain_classic.retrievers.document_compressors.cross_encoder_rerank import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_core.prompts import PromptTemplate

try:
    from langchain_ollama import ChatOllama
except ImportError:
    from langchain_community.chat_models import ChatOllama

from backend.utils.telemetry import ResourceMonitor
from backend.services.ingestion_service import SimpleFileStore

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    dataset_path = os.path.join(base_dir, 'backend', 'evals', 'synthetic_dataset_50.json')
    export_csv = os.path.join(base_dir, 'backend', 'evals', 'blind_grading_matrix.csv')
    
    # 1. Load the original dataset
    with open(dataset_path, 'r', encoding='utf-8') as f:
        ds = json.load(f)
        
    first_35 = ds[:35]
    
    # 2. Read the existing matrix to find which of the first 35 are missing
    df_blind = pd.read_csv(export_csv)
    existing_queries = set(df_blind["Query"].tolist())
    
    target_queries = []
    for test_case in first_35:
        if test_case["question"] not in existing_queries:
            target_queries.append(test_case)
            if len(target_queries) == 5:
                break
                
    logger.info(f"Selected {len(target_queries)} queries for completion.")
    for i, q in enumerate(target_queries):
        logger.info(f"Missing Query {i+1}: {q['question'][:100]}...")
        
    # 3. Setup Champion RAG pipeline (using chroma_db at root level)
    logger.info("Initializing Dense Embeddings: all-MiniLM-L6-v2")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    logger.info("Setting up Champion RAG pipeline (using root chroma_db)...")
    vectorstore = Chroma(persist_directory=os.path.join(base_dir, "chroma_db"), embedding_function=embeddings)
    store = SimpleFileStore(os.path.join(base_dir, "parent_document_store"))
    
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    
    base_retriever = ParentDocumentRetriever(
        vectorstore=vectorstore, docstore=store,
        child_splitter=child_splitter, parent_splitter=parent_splitter,
        search_kwargs={"k": 15}
    )
    
    cross_encoder = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    compressor = CrossEncoderReranker(model=cross_encoder, top_n=3)
    champion_retriever = ContextualCompressionRetriever(base_compressor=compressor, base_retriever=base_retriever)
    
    # 4. Load Models
    logger.info("Loading Models from local Ollama...")
    llama3 = ChatOllama(model="llama3", temperature=0)
    gemma2 = ChatOllama(model="gemma2:9b", temperature=0)
    
    rag_prompt = PromptTemplate.from_template("Context: {context}\nQuestion: {question}")
    
    new_rows = []
    
    # 5. Generation loop
    for idx, test_case in enumerate(target_queries):
        qid_num = 31 + idx
        q_id = f"QID-{qid_num:03d}"
        query = test_case["question"]
        
        logger.info(f"--- Running {q_id} ---")
        logger.info(f"Query: {query}")
        
        def run_generation(model_instance, prompt_text, cond_name):
            start = time.time()
            ttft = None
            response_content = ""
            with ResourceMonitor() as monitor:
                try:
                    for chunk in model_instance.stream(prompt_text):
                        monitor.record_chunk()
                        if ttft is None:
                            ttft = time.time() - start
                        response_content += chunk.content
                except Exception as e:
                    logger.error(f"Failed to generate for {cond_name}: {e}")
                    response_content = "FAILED: Model Offline or Not Found"
            if ttft is None:
                ttft = time.time() - start
            
            ttft_ms = ttft * 1000
            peak_ram = monitor.get_peak_ram()
            logger.info(f"[{q_id}] [{cond_name}] Response: {response_content[:150]}...")
            logger.info(f"[{q_id}] [{cond_name}] TTFT: {ttft_ms:.2f} ms | Peak RAM: {peak_ram:.2f} MB")
            return response_content, ttft, peak_ram

        # A: Llama Zero Shot (C1)
        resp_A, ttft_A, ram_A = run_generation(llama3, query, "C1: Llama3 Zero Shot")
        
        # Retrieval
        logger.info(f"Retrieving context for {q_id}...")
        retrieved = champion_retriever.invoke(query)
        ctx = "\n".join([d.page_content for d in retrieved])
        f_prompt = rag_prompt.format(context=ctx, question=query)
        
        # B: Llama RAG (C2)
        resp_B, ttft_B, ram_B = run_generation(llama3, f_prompt, "C2: Llama3 Champion RAG")
        
        # C: Gemma 2 RAG (C4)
        resp_C, ttft_C, ram_C = run_generation(gemma2, f_prompt, "C4: Gemma2 Champion RAG")
        
        new_rows.append({
            "Query_ID": q_id,
            "Query": query,
            "Llama3_ZeroShot_Response": resp_A,
            "Llama3_RAG_Response": resp_B,
            "Gemma2_RAG_Response": resp_C,
            "Llama3_ZS_TTFT": f"{ttft_A:.2f}",
            "Llama3_RAG_TTFT": f"{ttft_B:.2f}",
            "Gemma2_RAG_TTFT": f"{ttft_C:.2f}",
            "Llama3_ZS_RAM": f"{ram_A:.2f}",
            "Llama3_RAG_RAM": f"{ram_B:.2f}",
            "Gemma2_RAG_RAM": f"{ram_C:.2f}"
        })
        
    # Append to blind_grading_matrix.csv
    df_new = pd.DataFrame(new_rows)
    df_updated = pd.concat([df_blind, df_new], ignore_index=True)
    df_updated.to_csv(export_csv, index=False)
    
    logger.info(f"Successfully appended QID-031 to QID-035. New row count: {len(df_updated)}")

if __name__ == "__main__":
    main()
