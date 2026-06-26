import os
import json
import logging
from collections.abc import Iterator, Sequence
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.retrievers.parent_document_retriever import ParentDocumentRetriever
from langchain_core.documents import Document
from langchain_core.stores import BaseStore

class SimpleFileStore(BaseStore[str, Document]):
    def __init__(self, path: str):
        self.path = path
        os.makedirs(self.path, exist_ok=True)
        
    def _get_path(self, key: str) -> str:
        safe_key = key.replace('/', '_').replace('\\', '_')
        return os.path.join(self.path, f"{safe_key}.json")
        
    def mget(self, keys: Sequence[str]) -> list[Document | None]:
        results = []
        for key in keys:
            fp = self._get_path(key)
            if os.path.exists(fp):
                with open(fp, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    results.append(Document(page_content=data["page_content"], metadata=data.get("metadata", {})))
            else:
                results.append(None)
        return results

    def mset(self, key_value_pairs: Sequence[tuple[str, Document]]) -> None:
        for key, doc in key_value_pairs:
            fp = self._get_path(key)
            with open(fp, "w", encoding="utf-8") as f:
                json.dump({"page_content": doc.page_content, "metadata": doc.metadata}, f)

    def mdelete(self, keys: Sequence[str]) -> None:
        for key in keys:
            fp = self._get_path(key)
            if os.path.exists(fp):
                os.remove(fp)

    def yield_keys(self, prefix: str | None = None) -> Iterator[str]:
        for filename in os.listdir(self.path):
            if filename.endswith(".json"):
                key = filename[:-5]
                if prefix is None or key.startswith(prefix):
                    yield key

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def run_ingestion():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    docs_dir = os.path.join(base_dir, 'backend', 'docs', 'owasp_top10_2025')
    chroma_db_dir = os.path.join(base_dir, 'chroma_db_advanced')

    logger.info(f"Loading documents from {docs_dir}")
    loader = DirectoryLoader(docs_dir, glob="**/*.md", loader_cls=TextLoader)
    documents = loader.load()

    logger.info(f"Loaded {len(documents)} document(s). Setting up ParentDocumentRetriever...")
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    logger.info(f"Saving to Chroma DB at {chroma_db_dir}")
    vectorstore = Chroma(
        embedding_function=embeddings,
        persist_directory=chroma_db_dir
    )
    store_dir = os.path.join(base_dir, 'parent_document_store')
    store = SimpleFileStore(store_dir)

    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)

    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter
    )

    logger.info("Adding documents to retriever...")
    retriever.add_documents(documents, ids=None)

    # Some versions require persist(), some auto-persist. Let's try .persist() just in case.
    if hasattr(vectorstore, "persist"):
        vectorstore.persist()

    # Get the total count from the collection
    try:
        count = vectorstore._collection.count()
    except Exception:
        count = "Unknown"

    logger.info(f"SUCCESS: OWASP 2025 Vault established. Total child vectors in DB: {count}")
    logger.info(f"Total parent documents in store: {len(list(store.yield_keys()))}")

if __name__ == "__main__":
    run_ingestion()
