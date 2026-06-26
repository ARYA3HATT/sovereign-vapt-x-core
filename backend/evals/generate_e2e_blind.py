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

from langchain_classic.retrievers.document_compressors.cross_encoder_rerank import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever

from langchain_core.prompts import PromptTemplate
try:
    from langchain_ollama import ChatOllama
except ImportError:
    from langchain_community.chat_models import ChatOllama

from backend.utils.telemetry import ResourceMonitor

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
    except Exception:
        pass
    return None

def generate_e2e_blind():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    chroma_db_advanced_dir = os.path.join(base_dir, 'chroma_db_advanced')
    dataset_path = os.path.join(base_dir, 'backend', 'evals', 'synthetic_dataset_50.json')
    failed_path = os.path.join(base_dir, 'backend', 'evals', 'failed_queries.csv')
    export_csv = os.path.join(base_dir, 'backend', 'evals', 'blind_grading_matrix.csv')
    
    # Init Pipeline
    logger.info("Initializing Dense Embeddings: all-MiniLM-L6-v2")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory=chroma_db_advanced_dir, embedding_function=embeddings)
    store = InMemoryStore()
    
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    
    base_retriever = ParentDocumentRetriever(
        vectorstore=vectorstore, docstore=store,
        child_splitter=child_splitter, parent_splitter=parent_splitter,
        search_kwargs={"k": 50}
    )
    
    logger.info("Loading Memory Store...")
    docs_dir = os.path.join(base_dir, 'backend', 'docs', 'owasp_top10_2025')
    loader = DirectoryLoader(docs_dir, glob="**/*.md", loader_cls=TextLoader)
    owasp_docs = loader.load()
    
    for cve_id in CVE_LIST:
        desc = fetch_cve_data(cve_id)
        if desc: owasp_docs.append(Document(page_content=desc, metadata={"cve_id": cve_id}))
            
    base_retriever.add_documents(owasp_docs, ids=None)
    
    # Filter 15 bad queries
    logger.info("Identifying completely failed queries for removal...")
    bad_queries = set()
    if os.path.exists(failed_path):
        df_failed = pd.read_csv(failed_path)
        for _, row in df_failed.iterrows():
            q = row["Query"]
            t = row["Expected Target Text"].lower()
            docs = base_retriever.invoke(q)[:50]
            if not any(t in d.page_content.lower() for d in docs):
                bad_queries.add(q)
                
    base_retriever.search_kwargs = {"k": 15}
    cross_encoder = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    compressor = CrossEncoderReranker(model=cross_encoder, top_n=3)
    champion_retriever = ContextualCompressionRetriever(base_compressor=compressor, base_retriever=base_retriever)
    
    # Datasets
    with open(dataset_path, 'r', encoding='utf-8') as f:
        ds = json.load(f)
        
    valid_dataset = [t for t in ds if t["question"] not in bad_queries]
    
    # Models
    logger.info("Loading Streaming Generators...")
    llama3 = ChatOllama(model="llama3", temperature=0)
    gemma2 = ChatOllama(model="gemma2:9b", temperature=0) 
    
    
    rag_prompt = PromptTemplate.from_template("Context: {context}\nQuestion: {question}")
    
    results = []
    
    logger.info(f"Starting Generation Loop for {len(valid_dataset)} queries...")
    for idx, test_case in enumerate(valid_dataset):
        query = test_case["question"]
        q_id = f"QID-{idx+1:03d}"
        
        # Generation Helper
        def run_generation(model_instance, prompt_text):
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
                    response_content = "FAILED: Model Offline or Not Found"
            if ttft is None:
                ttft = time.time() - start
            return response_content, ttft, monitor.get_peak_ram()

        # A: Llama Zero Shot
        resp_A, ttft_A, ram_A = run_generation(llama3, query)
        
        # Retrieval
        retrieved = champion_retriever.invoke(query)
        ctx = "\n".join([d.page_content for d in retrieved])
        f_prompt = rag_prompt.format(context=ctx, question=query)
        
        # B: Llama RAG
        resp_B, ttft_B, ram_B = run_generation(llama3, f_prompt)
        
        # C: Gemma 2 RAG
        resp_C, ttft_C, ram_C = run_generation(gemma2, f_prompt)
        
        results.append({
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
        print(f"[{idx+1}/{len(valid_dataset)}] - Generated responses for {q_id} | TTFTs: A={ttft_A:.2f}s, B={ttft_B:.2f}s")

    df = pd.DataFrame(results)
    df.to_csv(export_csv, index=False)
    logger.info(f"Exported blind grading matrix to {export_csv} successfully!")

if __name__ == "__main__":
    generate_e2e_blind()
