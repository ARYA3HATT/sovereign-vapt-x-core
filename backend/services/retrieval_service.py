import os
import logging
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate

# Try to use new langchain-ollama, fallback to community if not installed
try:
    from langchain_ollama import ChatOllama
except ImportError:
    from langchain_community.chat_models import ChatOllama

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def run_retrieval():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    chroma_db_dir = os.path.join(base_dir, 'chroma_db')

    logger.info("Loading HuggingFace embeddings model: all-MiniLM-L6-v2")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    logger.info(f"Loading Chroma DB from {chroma_db_dir}")
    vectorstore = Chroma(persist_directory=chroma_db_dir, embedding_function=embeddings)

    query = "What are the exact mitigation strategies for Broken Access Control according to the new OWASP Top 10?"
    
    # Retrieve the top 3 most relevant chunked documents
    logger.info(f"Executing similarity search for top 3 documents. Query: '{query}'")
    docs = vectorstore.similarity_search(query, k=3)

    print("\n" + "="*60)
    print("RETRIEVED CONTEXT CHUNKS")
    print("="*60)
    for idx, doc in enumerate(docs):
        print(f"\n--- Chunk {idx + 1} ---")
        print(f"Metadata: {doc.metadata}")
        print(f"Content:\n{doc.page_content.strip()}")
    print("\n" + "="*60)

    # Prepare context
    context = "\n\n".join([doc.page_content for doc in docs])

    # Strict prompt template
    template_str = (
        "You are a senior security engineer. Answer the user's question using ONLY the provided context. "
        "If the context does not contain the answer, say 'Insufficient data'. \n\n"
        "Context: {context} \n\n"
        "Question: {question}"
    )
    prompt = PromptTemplate.from_template(template_str)

    logger.info("Initializing local LLMs (llama3, gemma2:9b) with temperature=0")
    llm_llama3 = ChatOllama(model="llama3", temperature=0)
    llm_gemma2 = ChatOllama(model="gemma2:9b", temperature=0)

    chain_llama3 = prompt | llm_llama3
    chain_gemma2 = prompt | llm_gemma2

    logger.info("Invoking Llama 3 chain...")
    response_llama3 = chain_llama3.invoke({"context": context, "question": query})

    logger.info("Invoking Gemma 2 chain...")
    response_gemma2 = chain_gemma2.invoke({"context": context, "question": query})

    print("\n" + "="*60)
    print("LLAMA 3 RESPONSE")
    print("="*60)
    print(response_llama3.content if hasattr(response_llama3, 'content') else response_llama3)

    print("\n" + "="*60)
    print("GEMMA 2 (9B) RESPONSE")
    print("="*60)
    print(response_gemma2.content if hasattr(response_gemma2, 'content') else response_gemma2)
    print("\n" + "="*60 + "\n")

if __name__ == "__main__":
    run_retrieval()
