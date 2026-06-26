import os
import logging
import json
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

TEST_SUITE = [
    {
        "query": "What is the primary mitigation for Broken Access Control?",
        "target": "Access Control"
    },
    {
        "query": "Details on the OpenSSH forwarded ssh-agent RCE.",
        "target": "CVE-2023-38408"
    },
    {
        "query": "How does the Log4j vulnerability execute code?",
        "target": "CVE-2021-44228"
    },
    {
        "query": "Describe Mishandling of Exceptional Conditions.",
        "target": "Exceptional Conditions"
    },
    {
        "query": "What is the XZ Utils supply chain compromise?",
        "target": "CVE-2024-3094"
    }
]

def run_evaluation():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    chroma_db_cyber_dir = os.path.join(base_dir, 'chroma_db_cyber')
    
    logger.info("Initializing Domain-Specific model: jackaduma/SecBERT")
    embeddings = HuggingFaceEmbeddings(model_name="jackaduma/SecBERT")
    
    logger.info(f"Loading Challenger Chroma DB from {chroma_db_cyber_dir}")
    vectorstore = Chroma(persist_directory=chroma_db_cyber_dir, embedding_function=embeddings)
    
    hits = 0
    total = len(TEST_SUITE)
    
    logger.info("Starting Hit Rate@3 Challenger Evaluation...")
    print("\n" + "="*70)
    for index, test_case in enumerate(TEST_SUITE):
        query = test_case["query"]
        target = test_case["target"]
        
        # Retrieve top k=3 chunks
        docs = vectorstore.similarity_search(query, k=3)
        
        is_hit = False
        target_lower = target.lower()
        
        for doc in docs:
            content_lower = doc.page_content.lower()
            metadata_str_lower = json.dumps(doc.metadata).lower()
            
            # Check if Target string exists in page_content or metadata
            if target_lower in content_lower or target_lower in metadata_str_lower:
                is_hit = True
                break
        
        if is_hit:
            hits += 1
            print(f"[Query {index+1}/{total}] {query}")
            print(f"   => Result: HIT (Target '{target}' found)")
        else:
            print(f"[Query {index+1}/{total}] {query}")
            print(f"   => Result: MISS (Target '{target}' NOT found)")
            
    print("="*70 + "\n")
    
    hit_rate = (hits / total) * 100
    logger.info(f"CHALLENGER EVALUATION COMPLETE - Final Score (Hit Rate@3): {hit_rate:.2f}% ({hits}/{total})\n")

if __name__ == "__main__":
    run_evaluation()
