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
from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import PromptTemplate

try:
    from langchain_ollama import ChatOllama
except ImportError:
    from langchain_community.chat_models import ChatOllama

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

def run_cognitive_router():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    chroma_db_advanced_dir = os.path.join(base_dir, 'chroma_db_advanced')
    dataset_path = os.path.join(base_dir, 'backend', 'evals', 'synthetic_dataset_50.json')
    
    # 1. Init Data & Embeddings
    logger.info("Initializing Dense Embeddings: all-MiniLM-L6-v2")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    logger.info(f"Connecting to Advanced Chroma DB at {chroma_db_advanced_dir}")
    vectorstore = Chroma(persist_directory=chroma_db_advanced_dir, embedding_function=embeddings)
    store = InMemoryStore()
    
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    
    # General Dense Route (ParentDocumentRetriever)
    general_retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
        search_kwargs={"k": 3}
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
    general_retriever.add_documents(combined_docs, ids=None)
    
    # 2. Build Exact Sparse Route (BM25) with all 2000-char parent docs
    # Extract docs from InMemoryStore
    parent_docs = []
    for key in store.yield_keys():
        document_bytes_or_doc = store.mget([key])[0]
        parent_docs.append(document_bytes_or_doc)
        
    logger.info(f"Extracted {len(parent_docs)} parent documents. Initializing BM25Retriever...")
    exact_retriever = BM25Retriever.from_documents(parent_docs)
    exact_retriever.k = 3
    
    # 3. Setup LLM routing agents
    logger.info("Initializing Agentic LLM: ChatOllama (llama3, temp=0)")
    llm = ChatOllama(model="llama3", temperature=0)
    
    route_prompt_template = (
        "You are a routing agent. Analyze this query: '{query}'. "
        "If it asks for specific CVEs, exact software versions, or strict error codes, output EXACT. "
        "If it describes a complex, abstract threat-modeling scenario, output CONCEPTUAL. "
        "Otherwise, output GENERAL. Output ONLY the single categorical word."
    )
    route_prompt = PromptTemplate.from_template(route_prompt_template)
    route_chain = route_prompt | llm
    
    hyde_prompt_template = "Write a 2-sentence hypothetical technical answer to: {query}"
    hyde_prompt = PromptTemplate.from_template(hyde_prompt_template)
    hyde_chain = hyde_prompt | llm
    
    # 4. Evaluation Loop
    logger.info(f"Loading synthetic dataset from {dataset_path}")
    with open(dataset_path, 'r', encoding='utf-8') as f:
        synthetic_dataset = json.load(f)
        
    hits = 0
    total = len(synthetic_dataset)
    rr_list = []
    ndcg_list = []
    routes_taken = {"EXACT": 0, "CONCEPTUAL": 0, "GENERAL": 0, "UNKNOWN": 0}
    
    logger.info(f"Starting Cognitive Routing Evaluation on {total} questions...")
    print("\n" + "="*70)
    
    for idx, test_case in enumerate(synthetic_dataset):
        query = test_case["question"]
        target = test_case["target_content"]
        target_lower = target.lower()
        
        # Step A: Classify
        try:
            route_resp = route_chain.invoke({"query": query})
            route = route_resp.content.strip().upper()
        except Exception as e:
            logger.error(f"Routing failed, defaulting to GENERAL. Error: {e}")
            route = "GENERAL"
            
        if "EXACT" in route:
            route = "EXACT"
        elif "CONCEPTUAL" in route:
            route = "CONCEPTUAL"
        elif "GENERAL" in route:
            route = "GENERAL"
        else:
            route = "UNKNOWN"
            
        routes_taken[route] = routes_taken.get(route, 0) + 1
        
        # Step B: Execute Route
        retrieved_docs = []
        if route == "EXACT":
            retrieved_docs = exact_retriever.invoke(query)
        elif route == "CONCEPTUAL":
            try:
                hyde_resp = hyde_chain.invoke({"query": query})
                hyde_answer = hyde_resp.content.strip()
                # Run the conceptual generated answer into the dense retriever
                retrieved_docs = general_retriever.invoke(hyde_answer)
            except Exception as e:
                logger.error(f"HyDE failed, falling back to General. Error: {e}")
                retrieved_docs = general_retriever.invoke(query)
        else:
            retrieved_docs = general_retriever.invoke(query)
            
        top_3_docs = retrieved_docs[:3]
        
        # Step C: Score
        relevance_array = []
        for doc in top_3_docs:
            if target_lower in doc.page_content.lower():
                relevance_array.append(1)
            else:
                relevance_array.append(0)
                
        while len(relevance_array) < 3:
            relevance_array.append(0)
            
        hit_rate = 1 if 1 in relevance_array else 0
        hits += hit_rate
        
        rr = 0.0
        if hit_rate == 1:
            first_hit_idx = relevance_array.index(1)
            rr = 1.0 / (first_hit_idx + 1)
        rr_list.append(rr)
        
        if hit_rate == 0:
            ndcg = 0.0
        else:
            y_true = np.asarray([relevance_array])
            y_score = np.asarray([[3, 2, 1]])
            ndcg = ndcg_score(y_true, y_score, k=3)
        ndcg_list.append(ndcg)
        
        print(f"[{idx+1:02d}/{total:02d}] Route: {route:<10} | Hit: {hit_rate} | RR: {rr:.2f} | NDCG: {ndcg:.2f}")

    print("="*70 + "\n")
    
    final_hit_rate = (hits / total) * 100
    mrr = np.mean(rr_list)
    avg_ndcg = np.mean(ndcg_list)
    
    logger.info(f"ROUTING DISTRIBUTION: {routes_taken}")
    logger.info(f"FINAL COGNITIVE ROUTER HIT RATE@3: {final_hit_rate:.2f}%")
    logger.info(f"FINAL COGNITIVE ROUTER MRR:        {mrr:.4f}")
    logger.info(f"FINAL COGNITIVE ROUTER NDCG@3:     {avg_ndcg:.4f}")

if __name__ == "__main__":
    run_cognitive_router()
