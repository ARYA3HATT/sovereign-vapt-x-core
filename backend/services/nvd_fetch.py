import os
import time
import requests
import logging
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
        
        # NVD vulnerability parsing
        vulns = data.get("vulnerabilities", [])
        if vulns:
            # According to NVD API 2.0
            cve_obj = vulns[0].get("cve", {})
            descriptions = cve_obj.get("descriptions", [])
            if descriptions:
                # extract the primary vulnerability description
                desc_val = descriptions[0].get("value", "")
                for d in descriptions:
                    if d.get("lang") == "en":
                        desc_val = d.get("value", "")
                        break
                return desc_val
    except Exception as e:
        logger.error(f"Failed to fetch or parse {cve_id}: {e}")
    return None

def run_nvd_fetch():
    documents = []
    
    for i, cve_id in enumerate(CVE_LIST):
        desc = fetch_cve_data(cve_id)
        if desc:
            doc = Document(page_content=desc, metadata={"cve_id": cve_id})
            documents.append(doc)
            logger.info(f"Successfully created document for {cve_id}.")
        
        # Strict time.sleep(3) to prevent NVD IP Ban
        if i < len(CVE_LIST) - 1:
            logger.info("Sleeping for 3 seconds...")
            time.sleep(3)
        
    if not documents:
        logger.error("No documents to embed. Exiting.")
        return

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    chroma_db_dir = os.path.join(base_dir, 'chroma_db')

    logger.info(f"Loading HuggingFace embeddings model: all-MiniLM-L6-v2")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    logger.info(f"Injecting into Chroma DB at {chroma_db_dir}")
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=chroma_db_dir
    )
    
    # Persist if needed by the version
    if hasattr(vectorstore, "persist"):
        vectorstore.persist()

    # Get total vector count
    try:
        new_total_count = vectorstore._collection.count()
    except Exception:
        new_total_count = len(documents)

    logger.info(f"SUCCESS: NVD data injected. Total vectors in DB: {new_total_count}")

if __name__ == "__main__":
    run_nvd_fetch()
