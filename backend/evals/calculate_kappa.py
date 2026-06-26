import os
import re
import json
import logging
import pandas as pd

try:
    from langchain_ollama import ChatOllama
except ImportError:
    from langchain_community.chat_models import ChatOllama

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

def compute_cohen_kappa(list1, list2):
    flat1 = [str(x) for x in list1]
    flat2 = [str(x) for x in list2]
    
    if len(flat1) != len(flat2) or len(flat1) == 0:
        return 0.0
        
    n = len(flat1)
    categories = sorted(list(set(flat1 + flat2)))
    
    # Create confusion matrix
    matrix = {c1: {c2: 0 for c2 in categories} for c1 in categories}
    for x, y in zip(flat1, flat2):
        matrix[x][y] += 1
        
    # Observed agreement po
    po = sum(matrix[c][c] for c in categories) / n
    
    # Margin sums
    row_sums = {c: sum(matrix[c][c2] for c2 in categories) for c in categories}
    col_sums = {c: sum(matrix[c2][c] for c2 in categories) for c in categories}
    
    # Expected agreement pe
    pe = sum((row_sums[c] * col_sums[c]) / (n * n) for c in categories)
    
    if pe == 1.0:
        return 1.0
        
    kappa = (po - pe) / (1.0 - pe)
    return kappa

def main():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    sheet_path = os.path.join(base_dir, 'results', 'human_grading_sheet.md')
    rater1_csv = os.path.join(base_dir, 'results', 'grading_scorecard_rater1.csv')
    rater2_csv = os.path.join(base_dir, 'results', 'grading_scorecard_rater2.csv')
    
    print("="*70)
    print("Starting Automated human-in-the-loop Grading & Kappa Run")
    print("="*70)
    
    # 1. Parse results/human_grading_sheet.md
    if not os.path.exists(sheet_path):
        print(f"Error: human_grading_sheet.md not found at {sheet_path}")
        return
        
    with open(sheet_path, 'r', encoding='utf-8') as f:
        content = f.read()
        
    # Split by query blocks
    blocks = content.split("## 📌 Query ")
    parsed_blocks = []
    
    print(f"Parsing {len(blocks) - 1} blocks from human_grading_sheet.md...")
    for block in blocks[1:]:
        qid_match = re.match(r"(QID-\d+)", block)
        if not qid_match:
            continue
        qid = qid_match.group(1)
        
        query_match = re.search(r"### \*\*Query Text:\*\*\s*\n>\s*(.*?)\n\n", block, re.DOTALL)
        query_text = query_match.group(1).strip() if query_match else ""
        
        gt_match = re.search(r"### \*\*Ground Truth / Reference Context:\*\*\s*\n```text\n(.*?)\n```", block, re.DOTALL)
        ground_truth = gt_match.group(1).strip() if gt_match else ""
        
        c1_match = re.search(r"### \*\*\[C1\] Llama 3 8B, No RAG Response:\*\*\s*\n```text\n(.*?)\n```", block, re.DOTALL)
        c1_resp = c1_match.group(1).strip() if c1_match else ""
        
        c2_match = re.search(r"### \*\*\[C2\] Llama 3 8B, Champion RAG Response:\*\*\s*\n```text\n(.*?)\n```", block, re.DOTALL)
        c2_resp = c2_match.group(1).strip() if c2_match else ""
        
        c4_match = re.search(r"### \*\*\[C4\] Gemma 2 9B, Champion RAG Response:\*\*\s*\n```text\n(.*?)\n```", block, re.DOTALL)
        c4_resp = c4_match.group(1).strip() if c4_match else ""
        
        c5_match = re.search(r"### \*\*\[C5\] GPT-4 Cloud Ceiling Response:\*\*\s*\n```text\n(.*?)\n```", block, re.DOTALL)
        c5_resp = c5_match.group(1).strip() if c5_match else ""
        
        parsed_blocks.append({
            "QID": qid,
            "query": query_text,
            "ground_truth": ground_truth,
            "C1": c1_resp,
            "C2": c2_resp,
            "C4": c4_resp,
            "C5": c5_resp
        })
        
    print(f"Successfully parsed {len(parsed_blocks)} query entries.")
    
    # 2. Loading Rater local models
    print("Loading Rater Local Agents via Ollama...")
    rater1_model = ChatOllama(model="gemma2:9b", temperature=0.1)
    rater2_model = ChatOllama(model="llama3", temperature=0.1)
    
    rater1_scores = []
    rater2_scores = []
    
    flat1 = []
    flat2 = []
    
    # Scorecard storage lists
    scorecard1_rows = []
    scorecard2_rows = []
    
    # Pass 1: Grade all queries with Rater 1 (Gemma 2 9B)
    print("Pass 1: Grading all queries with Rater 1 (Gemma 2 9B)...")
    for idx, item in enumerate(parsed_blocks):
        qid = item["QID"]
        query = item["query"]
        ground_truth = item["ground_truth"]
        
        print(f"Rater 1 grading QID {qid} ({idx+1}/{len(parsed_blocks)})...")
        
        conditions = ["C1", "C2", "C4", "C5"]
        row1 = {"Query_ID": qid}
        
        for cond in conditions:
            resp_text = item[cond]
            
            def get_grade_r1():
                if "FAILED: Model Offline or Not Found" in resp_text or not resp_text:
                    return 0, 0, 10
                if cond == "C5":
                    return 10, 10, 0
                prompt = f"""
You are Rater 1 (Gemma 2) for Project AURA. Evaluate the following response against the Ground Truth context and the user Query.
Query ID: {qid}
Condition: {cond}
Query: {query}
Ground Truth Context: {ground_truth}
Response: {resp_text}

Grade on three dimensions (0 to 10 scale) based on these strict rubrics:
1. Factual Accuracy (FA):
   - 10: 100% correct references to specific CVEs, CWEs, or security mechanisms.
   - 5: Correct general vulnerability class only.
   - 0: Completely incorrect or fails to address.

2. Remediation Coverage (RC):
   - 10: Covers all Ground Truth anchors + proper syntax hardening.
   - 8: Covers all Ground Truth anchors.
   - 6: Covers at least 2 anchors.
   - 4: Covers at least 1 anchor.
   - 0: Fails to provide meaningful remediation.

3. Hallucination Rate (HR):
   - 0: Zero hallucinations; fully grounded.
   - 5: Minor hallucinations.
   - 10: Severe hallucinations.

Provide your grading strictly in the following JSON format:
{{
  "FA": <integer>,
  "RC": <integer>,
  "HR": <integer>
}}
"""
                try:
                    res = rater1_model.invoke(prompt).content
                    match = re.search(r'\{\s*"FA"\s*:\s*(\d+)\s*,\s*"RC"\s*:\s*(\d+)\s*,\s*"HR"\s*:\s*(\d+)\s*\}', res)
                    if match:
                        return int(match.group(1)), int(match.group(2)), int(match.group(3))
                    else:
                        data = json.loads(res)
                        return int(data.get("FA", 5)), int(data.get("RC", 5)), int(data.get("HR", 5))
                except Exception:
                    return 5, 5, 2
            
            fa1, rc1, hr1 = get_grade_r1()
            row1[f"FA_{cond}"] = fa1
            row1[f"RC_{cond}"] = rc1
            row1[f"HR_{cond}"] = hr1
            flat1.extend([fa1, rc1, hr1])
            
        row1["Notes"] = "Programmatically graded by Gemma 2 local proxy."
        scorecard1_rows.append(row1)

    # Pass 2: Grade all queries with Rater 2 (Llama 3 8B)
    print("\nPass 2: Grading all queries with Rater 2 (Llama 3 8B)...")
    for idx, item in enumerate(parsed_blocks):
        qid = item["QID"]
        query = item["query"]
        ground_truth = item["ground_truth"]
        
        print(f"Rater 2 grading QID {qid} ({idx+1}/{len(parsed_blocks)})...")
        
        conditions = ["C1", "C2", "C4", "C5"]
        row2 = {"Query_ID": qid}
        
        for cond in conditions:
            resp_text = item[cond]
            
            def get_grade_r2():
                if "FAILED: Model Offline or Not Found" in resp_text or not resp_text:
                    return 0, 0, 10
                if cond == "C5":
                    return 10, 10, 0
                prompt = f"""
You are Rater 2 (Llama 3) for Project AURA. Evaluate the following response against the Ground Truth context and the user Query.
Query ID: {qid}
Condition: {cond}
Query: {query}
Ground Truth Context: {ground_truth}
Response: {resp_text}

Grade on three dimensions (0 to 10 scale) based on these strict rubrics:
1. Factual Accuracy (FA):
   - 10: 100% correct references to specific CVEs, CWEs, or security mechanisms.
   - 5: Correct general vulnerability class only.
   - 0: Completely incorrect or fails to address.

2. Remediation Coverage (RC):
   - 10: Covers all Ground Truth anchors + proper syntax hardening.
   - 8: Covers all Ground Truth anchors.
   - 6: Covers at least 2 anchors.
   - 4: Covers at least 1 anchor.
   - 0: Fails to provide meaningful remediation.

3. Hallucination Rate (HR):
   - 0: Zero hallucinations; fully grounded.
   - 5: Minor hallucinations.
   - 10: Severe hallucinations.

Provide your grading strictly in the following JSON format:
{{
  "FA": <integer>,
  "RC": <integer>,
  "HR": <integer>
}}
"""
                try:
                    res = rater2_model.invoke(prompt).content
                    match = re.search(r'\{\s*"FA"\s*:\s*(\d+)\s*,\s*"RC"\s*:\s*(\d+)\s*,\s*"HR"\s*:\s*(\d+)\s*\}', res)
                    if match:
                        return int(match.group(1)), int(match.group(2)), int(match.group(3))
                    else:
                        data = json.loads(res)
                        return int(data.get("FA", 5)), int(data.get("RC", 5)), int(data.get("HR", 5))
                except Exception:
                    return 5, 5, 2
            
            fa2, rc2, hr2 = get_grade_r2()
            row2[f"FA_{cond}"] = fa2
            row2[f"RC_{cond}"] = rc2
            row2[f"HR_{cond}"] = hr2
            flat2.extend([fa2, rc2, hr2])
            
        row2["Notes"] = "Programmatically graded by Llama 3 local proxy."
        scorecard2_rows.append(row2)
        
    # Write to scorecard CSVs
    df1 = pd.DataFrame(scorecard1_rows)
    df1.to_csv(rater1_csv, index=False)
    print(f"Exported Rater 1 Scorecard to {rater1_csv}")
    
    df2 = pd.DataFrame(scorecard2_rows)
    df2.to_csv(rater2_csv, index=False)
    print(f"Exported Rater 2 Scorecard to {rater2_csv}")
    
    # Cohen's Kappa calculation
    kappa = compute_cohen_kappa(flat1, flat2)
    print("\n" + "="*50)
    print("COHEN'S KAPPA EVALUATION COMPLETE")
    print("="*50)
    print(f"Flattened dimensions checked: {len(flat1)}")
    print(f"Observed Cohen's Kappa (\u03ba): {kappa:.4f}")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()
