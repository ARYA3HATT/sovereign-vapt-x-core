import os
import time
import requests
import logging
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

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

def run_challenger_ingestion():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    
    # 1. OWASP Ingestion
    docs_dir = os.path.join(base_dir, 'backend', 'docs', 'owasp_top10_2025')
    logger.info(f"Loading OWASP documents from {docs_dir}")
    loader = DirectoryLoader(docs_dir, glob="**/*.md", loader_cls=TextLoader)
    owasp_documents = loader.load()
    
    logger.info(f"Loaded {len(owasp_documents)} OWASP document(s). Splitting...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    owasp_chunks = text_splitter.split_documents(owasp_documents)
    logger.info(f"Generated {len(owasp_chunks)} OWASP chunks.")
    
    # 2. NVD Ingestion
    nvd_documents = []
    for i, cve_id in enumerate(CVE_LIST):
        desc = fetch_cve_data(cve_id)
        if desc:
            doc = Document(page_content=desc, metadata={"cve_id": cve_id})
            nvd_documents.append(doc)
            logger.info(f"Successfully created document for {cve_id}.")
        
        if i < len(CVE_LIST) - 1:
            logger.info("Sleeping for 3 seconds...")
            time.sleep(3)
    
    logger.info(f"Generated {len(nvd_documents)} NVD documents.")
    
    # 3. Integration
    combined_docs = owasp_chunks + nvd_documents
    logger.info(f"Total Combined Documents: {len(combined_docs)}")
    
    # 4. Embed & Save
    chroma_db_cyber_dir = os.path.join(base_dir, 'chroma_db_cyber')
    logger.info(f"Initializing Domain-Specific Model: jackaduma/SecBERT")
    embeddings = HuggingFaceEmbeddings(model_name="jackaduma/SecBERT")
    
    logger.info(f"Injecting into NEW Challenger Vault at {chroma_db_cyber_dir}")
    vectorstore = Chroma.from_documents(
        documents=combined_docs,
        embedding=embeddings,
        persist_directory=chroma_db_cyber_dir
    )
    
    if hasattr(vectorstore, "persist"):
        vectorstore.persist()
        
    try:
        count = vectorstore._collection.count()
    except Exception:
        count = len(combined_docs)
        
    logger.info(f"SUCCESS: Challenger Vault established at chroma_db_cyber/. Total vectors: {count}")

if __name__ == "__main__":
    run_challenger_ingestion()
