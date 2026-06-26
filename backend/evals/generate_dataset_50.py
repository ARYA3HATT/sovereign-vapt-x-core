import os
import random
import json
import logging
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate

try:
    from langchain_ollama import ChatOllama
except ImportError:
    from langchain_community.chat_models import ChatOllama

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def generate_synthetic_dataset_50():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    chroma_db_tight_dir = os.path.join(base_dir, 'chroma_db_tight')
    output_json_path = os.path.join(base_dir, 'backend', 'evals', 'synthetic_dataset_50.json')
    
    logger.info("Initializing Baseline model: all-MiniLM-L6-v2")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    logger.info(f"Loading Tight Chroma DB from {chroma_db_tight_dir}")
    vectorstore = Chroma(persist_directory=chroma_db_tight_dir, embedding_function=embeddings)
    
    # Extract documents from DB
    collection = vectorstore._collection
    results = collection.get(include=['documents', 'metadatas'])
    documents_count = len(results['documents'])
    
    logger.info(f"Retrieved {documents_count} total chunks from vector store.")
    
    if documents_count < 50:
        logger.warning(f"Fewer than 50 chunks available ({documents_count}). Using all available chunks.")
        num_samples = documents_count
    else:
        num_samples = 50
        
    sampled_indices = random.sample(range(documents_count), num_samples)
    
    logger.info("Initializing Llama 3 with temperature 0.7")
    llm = ChatOllama(model="llama3", temperature=0.7)
    
    prompt_template = (
        "You are a senior cybersecurity architect. Read the following text and write one highly specific, "
        "complex penetration testing or threat-modeling question where this exact text is the perfect remediation answer. "
        "Return ONLY the question string. Context: {chunk}"
    )
    prompt = PromptTemplate.from_template(prompt_template)
    chain = prompt | llm
    
    dataset = []
    
    logger.info(f"Starting Synthesis Loop over {num_samples} chunks...")
    print("\n" + "="*50)
    
    for i, idx in enumerate(sampled_indices):
        chunk_text = results['documents'][idx]
        metadata = results['metadatas'][idx]
        
        # Invoke Llama 3
        try:
            response = chain.invoke({"chunk": chunk_text})
            question = response.content.strip()
        except Exception as e:
            logger.error(f"Failed to generate question for chunk {idx}: {e}")
            question = "ERROR_GENERATING_QUESTION"
            
        print(f"[{i+1}/{num_samples}] Generated Question: {question}")
        
        dataset.append({
            "question": question,
            "target_content": chunk_text,
            "metadata": metadata
        })
        
    print("="*50 + "\n")
    
    # Save JSON
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=4)
        
    logger.info(f"SUCCESS: Synthetic dataset generated and saved to {output_json_path}")

if __name__ == "__main__":
    generate_synthetic_dataset_50()
