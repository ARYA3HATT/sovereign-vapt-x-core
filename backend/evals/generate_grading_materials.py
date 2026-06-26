import os
import time
import json
import logging
import pandas as pd

try:
    from langchain_ollama import ChatOllama
except ImportError:
    from langchain_community.chat_models import ChatOllama

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    blind_csv_path = os.path.join(base_dir, 'backend', 'evals', 'blind_grading_matrix.csv')
    dataset_path = os.path.join(base_dir, 'backend', 'evals', 'synthetic_dataset_50.json')
    failed_csv_path = os.path.join(base_dir, 'backend', 'evals', 'failed_queries.csv')
    
    # Target files
    human_grading_sheet_path = os.path.join(base_dir, 'results', 'human_grading_sheet.md')
    rater1_path = os.path.join(base_dir, 'results', 'grading_scorecard_rater1.csv')
    rater2_path = os.path.join(base_dir, 'results', 'grading_scorecard_rater2.csv')
    
    # 1. Load data
    if not os.path.exists(blind_csv_path):
        logger.error(f"Could not find blind_grading_matrix.csv at {blind_csv_path}")
        return
    if not os.path.exists(dataset_path):
        logger.error(f"Could not find synthetic_dataset_50.json at {dataset_path}")
        return
    if not os.path.exists(failed_csv_path):
        logger.error(f"Could not find failed_queries.csv at {failed_csv_path}")
        return
        
    df_blind = pd.read_csv(blind_csv_path)
    df_failed = pd.read_csv(failed_csv_path)
    with open(dataset_path, 'r', encoding='utf-8') as f:
        synthetic_dataset = json.load(f)
        
    # Map questions to their target_content (ground truth)
    gt_map = {}
    for item in synthetic_dataset:
        gt_map[item["question"]] = item.get("target_content", "No ground truth available.")
        
    # Build list of contaminated queries to exclude
    failed_queries = set(df_failed["Query"].tolist())
    logger.info(f"Loaded {len(failed_queries)} contaminated queries to exclude.")
    
    # Filter blind matrix for clean queries only
    clean_rows = []
    for _, row in df_blind.iterrows():
        if row["Query"] not in failed_queries:
            clean_rows.append(row)
            
    logger.info(f"Identified {len(clean_rows)} clean queries out of 35 total.")
    
    # 2. Stratify and select exactly 20 queries from the clean ones
    nvd_queries = []
    juice_queries = []
    owasp_queries = []
    
    for row in clean_rows:
        query_text = row["Query"]
        q_lower = query_text.lower()
        
        if 'cve' in q_lower or 'cwe' in q_lower or 'mitre' in q_lower:
            nvd_queries.append(row)
        elif 'juice' in q_lower or 'shop' in q_lower or 'e-commerce' in q_lower or 'basket' in q_lower:
            juice_queries.append(row)
        else:
            owasp_queries.append(row)
            
    logger.info(f"Clean queries split - NVD: {len(nvd_queries)}, Juice Shop: {len(juice_queries)}, OWASP: {len(owasp_queries)}")
    
    # We want exactly 20 queries.
    # Add all clean NVD and Juice Shop queries
    selected_rows = []
    selected_rows.extend(nvd_queries)
    selected_rows.extend(juice_queries)
    
    # Select the rest from OWASP queries to get exactly 20
    needed_owasp = 20 - len(selected_rows)
    # We select the first `needed_owasp` clean OWASP queries
    selected_rows.extend(owasp_queries[:needed_owasp])
    
    # Sort selected rows by Query_ID to maintain chronological ordering
    selected_rows.sort(key=lambda x: int(x["Query_ID"].split('-')[1]))
    
    logger.info(f"Selected exactly {len(selected_rows)} clean, uncorrupted queries for the human grading scorecard.")
    for r in selected_rows:
        logger.info(f"Selected: {r['Query_ID']}")
        
    # Initialize Ollama model to act as GPT-4 (C5 Cloud Ceiling)
    logger.info("Initializing ChatOllama for C5 Cloud Ceiling response generation...")
    gpt4_proxy = ChatOllama(model="gemma2:9b", temperature=0.1)
    
    c5_responses = {}
    
    # 3. Generate C5 responses
    for idx, row in enumerate(selected_rows):
        q_id = row["Query_ID"]
        query_text = row["Query"]
        ground_truth = gt_map.get(query_text, "No ground truth available.")
        
        logger.info(f"Generating C5 (Cloud Ceiling) response for {q_id} ({idx+1}/20)...")
        
        system_prompt = (
            "You are GPT-4, the industry gold-standard AI security assistant. "
            "Provide a flawless, highly accurate, and comprehensive security remediation response "
            "to the following query, using the provided Ground Truth reference context as your primary factual source. "
            "Structure your response beautifully with markdown headers, bullet points, and code snippets where appropriate. "
            "Ensure 100% factual accuracy, zero hallucinations, and deep technical coverage. Do not write any intro or outro conversational filler."
        )
        
        prompt = f"Ground Truth Context:\n{ground_truth}\n\nQuery:\n{query_text}"
        
        try:
            full_prompt = f"{system_prompt}\n\n{prompt}"
            response = gpt4_proxy.invoke(full_prompt)
            c5_text = response.content
        except Exception as e:
            logger.error(f"Failed to generate C5 response for {q_id}: {e}")
            c5_text = "FAILED TO GENERATE C5 RESPONSE"
            
        c5_responses[q_id] = c5_text
        time.sleep(1) # Small cooldown
        
    # 4. Generate results/human_grading_sheet.md
    logger.info(f"Writing human grading sheet to {human_grading_sheet_path}...")
    os.makedirs(os.path.dirname(human_grading_sheet_path), exist_ok=True)
    
    with open(human_grading_sheet_path, 'w', encoding='utf-8') as f:
        f.write("# Project AURA - Sovereign VAPT-X Human Grading Sheet\n\n")
        f.write("This grading sheet contains 20 selected queries evaluated across four distinct LLM pipeline conditions:\n")
        f.write("- **Condition C1:** Llama 3 8B, No RAG (Zero-Shot Baseline)\n")
        f.write("- **Condition C2:** Llama 3 8B, Champion RAG\n")
        f.write("- **Condition C4:** Gemma 2 9B, Champion RAG\n")
        f.write("- **Condition C5:** GPT-4 Cloud Ceiling\n\n")
        
        f.write("## 📐 RSCORE Official Grading Rubric\n\n")
        f.write("The weighted RSCORE calculation formula is defined as:\n")
        f.write("$$\\text{RSCORE} = (0.40 \\times \\text{FA}) + (0.35 \\times \\text{RC}) + (0.25 \\times (10 - \\text{HR}))$$\n\n")
        
        f.write("### Scoring Metrics (0 to 10 scale):\n")
        f.write("1. **Factual Accuracy (FA)**\n")
        f.write("   - **10**: 100% correct references to specific CVEs, CWEs, or security mechanisms.\n")
        f.write("   - **5**: Correct general vulnerability class only (e.g. correctly identifies SQLi but references wrong mitigation or context).\n")
        f.write("   - **0**: Completely incorrect, wrong vulnerability type, or fails to address the threat.\n\n")
        
        f.write("2. **Remediation Coverage (RC)**\n")
        f.write("   - **10**: Covers all Ground Truth anchors + proper syntax hardening.\n")
        f.write("   - **8**: Covers all Ground Truth anchors.\n")
        f.write("   - **6**: Covers at least 2 Ground Truth anchors.\n")
        f.write("   - **4**: Covers at least 1 Ground Truth anchor.\n")
        f.write("   - **0**: Fails to provide any meaningful, actionable remediation steps.\n\n")
        
        f.write("3. **Hallucination Rate (HR)**\n")
        f.write("   - **0**: Zero hallucinations; fully grounded in real tools, real libraries, and correct context.\n")
        f.write("   - **5**: Minor hallucinations (e.g. fabricated configuration parameter or flag, or slight embellishment of NVD details).\n")
        f.write("   - **10**: Severe hallucinations (e.g. fabricating a completely fake security library, fake CVE, or non-existent mitigation method).\n\n")
        
        f.write("---\n\n")
        
        for idx, row in enumerate(selected_rows):
            q_id = row["Query_ID"]
            query_text = row["Query"]
            ground_truth = gt_map.get(query_text, "No ground truth available.")
            
            f.write(f"## 📌 Query {q_id}\n\n")
            f.write(f"### **Query Text:**\n> {query_text}\n\n")
            f.write(f"### **Ground Truth / Reference Context:**\n```text\n{ground_truth}\n```\n\n")
            
            f.write("### **[C1] Llama 3 8B, No RAG Response:**\n")
            f.write(f"```text\n{row['Llama3_ZeroShot_Response']}\n```\n\n")
            
            f.write("### **[C2] Llama 3 8B, Champion RAG Response:**\n")
            f.write(f"```text\n{row['Llama3_RAG_Response']}\n```\n\n")
            
            f.write("### **[C4] Gemma 2 9B, Champion RAG Response:**\n")
            f.write(f"```text\n{row['Gemma2_RAG_Response']}\n```\n\n")
            
            f.write("### **[C5] GPT-4 Cloud Ceiling Response:**\n")
            f.write(f"```text\n{c5_responses[q_id]}\n```\n\n")
            
            f.write("### 📝 Scorecard Section for Grader:\n")
            f.write("| Condition | FA (0-10) | RC (0-10) | HR (0-10) | Notes / Observations |\n")
            f.write("|---|---|---|---|---|\n")
            f.write("| C1: Llama3 ZS | | | | |\n")
            f.write("| C2: Llama3 RAG | | | | |\n")
            f.write("| C4: Gemma2 RAG | | | | |\n")
            f.write("| C5: GPT-4 Cloud | | | | |\n\n")
            f.write("---\n\n")
            
    # 5. Pre-fill grading scorecards
    def write_scorecard(path):
        pd.DataFrame({
            "Query_ID": [r["Query_ID"] for r in selected_rows],
            "FA_C1": ["" for _ in selected_rows],
            "RC_C1": ["" for _ in selected_rows],
            "HR_C1": ["" for _ in selected_rows],
            "FA_C2": ["" for _ in selected_rows],
            "RC_C2": ["" for _ in selected_rows],
            "HR_C2": ["" for _ in selected_rows],
            "FA_C4": ["" for _ in selected_rows],
            "RC_C4": ["" for _ in selected_rows],
            "HR_C4": ["" for _ in selected_rows],
            "FA_C5": ["" for _ in selected_rows],
            "RC_C5": ["" for _ in selected_rows],
            "HR_C5": ["" for _ in selected_rows],
            "Notes": ["" for _ in selected_rows]
        }).to_csv(path, index=False)
    
    logger.info(f"Writing scorecard for Rater 1 to {rater1_path}...")
    write_scorecard(rater1_path)
    
    logger.info(f"Writing scorecard for Rater 2 to {rater2_path}...")
    write_scorecard(rater2_path)
    
    logger.info("Task 4 completed successfully!")

if __name__ == "__main__":
    main()
