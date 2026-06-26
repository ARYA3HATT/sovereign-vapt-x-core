import os
import json
import logging
from langchain_community.document_loaders import DirectoryLoader, TextLoader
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

from backend.services.ingestion_service import SimpleFileStore

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def run_mini_eval():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    dataset_path = os.path.join(base_dir, 'results', 'benchmark_dataset.json')
    chroma_db_dir = os.path.join(base_dir, 'chroma_db_advanced')
    store_dir = os.path.join(base_dir, 'parent_document_store')
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
        
    target_entries = dataset[:5]
    
    logger.info("Initializing Embeddings and Stores...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory=chroma_db_dir, embedding_function=embeddings)
    store = SimpleFileStore(store_dir)
    
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    
    base_retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
        search_kwargs={"k": 15}
    )
    
    logger.info("Initializing CrossEncoderReranker...")
    cross_encoder_model = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    compressor = CrossEncoderReranker(model=cross_encoder_model, top_n=3)
    
    champion_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever
    )
    
    logger.info("Loading Gemma 2 9B...")
    gemma2 = ChatOllama(model="gemma2:9b", temperature=0)
    
    rag_prompt = PromptTemplate.from_template(
        "You are an expert cybersecurity auditor. Use the following retrieved context to address the attack vector and provide remediation steps. If the context does not contain the answer, rely on your internal knowledge.\n\nContext:\n{context}\n\nVulnerability ID: {vuln_id}\nAttack Vector: {attack_vector}\n\nQuestion: Please provide a detailed remediation strategy for this attack vector."
    )
    
    results = []
    
    logger.info("Running Headless Mini-Eval for the first 5 entries...")
    for i, entry in enumerate(target_entries):
        vuln_id = entry["vulnerability_id"]
        attack_vector = entry["attack_vector"]
        
        logger.info(f"Processing {i+1}/5: {vuln_id} ({attack_vector})")
        
        # Retrieve context
        # We query the retriever using the attack vector and vuln ID
        query = f"{vuln_id} {attack_vector}"
        docs = champion_retriever.invoke(query)
        context = "\n\n".join([d.page_content for d in docs])
        
        prompt_str = rag_prompt.format(
            context=context,
            vuln_id=vuln_id,
            attack_vector=attack_vector
        )
        
        ans = gemma2.invoke(prompt_str)
        response_text = ans.content
        
        results.append({
            "vulnerability_id": vuln_id,
            "attack_vector": attack_vector,
            "response_text": response_text
        })
        
    out_path = os.path.join(base_dir, 'results', 'manual_audit_text.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)
        
    logger.info(f"Saved {len(results)} responses to {out_path}")
    
    print("\n--- FIRST 500 CHARACTERS OF OWASP A01:2021 (Var 1) ---")
    for r in results:
        if r["vulnerability_id"] == "OWASP A01:2021 (Var 1)":
            print(r["response_text"][:500])
            break

if __name__ == "__main__":
    run_mini_eval()
