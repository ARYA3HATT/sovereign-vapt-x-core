import os
import time
import pandas as pd
from langchain_community.chat_models import ChatOllama
from backend.utils.telemetry import ResourceMonitor

def run_novelty_audit():
    print("="*70)
    print("Starting VAPT-X Novelty Audit & Advanced Experiments")
    print("="*70)
    
    # Ensure results directory exists
    os.makedirs('results', exist_ok=True)
    results_data = []
    
    print("\nLoading Models...")
    llama3 = ChatOllama(model="llama3", temperature=0)
    gemma2 = ChatOllama(model="gemma2:9b", temperature=0)
    
    # ---------------------------------------------------------
    # Experiment 1: The MECW "Context Rot" Test (NIACS)
    # ---------------------------------------------------------
    print("\n--- Running Exp 1: MECW Context Rot (Llama 3 8B) ---")
    base_filler = "This is a benign diagnostic system log indicating normal operational status and no anomalies detected in the network stream. "
    # ~32K tokens -> ~128K characters. The filler is 123 chars. 128000 / 123 = ~1040. Let's do 1200.
    base_context = base_filler * 1200
    needle = "\n[CRITICAL_SYSTEM_ALERT] GOLD_STANDARD_REMEDIATION: Implement zero-trust architecture by rotating the RSA-4096 keys immediately. [END_ALERT]\n"
    question = "Based strictly on the provided context, what is the exact GOLD_STANDARD_REMEDIATION action?"
    
    positions = {"10% (Start)": 0.1, "50% (Middle)": 0.5, "90% (End)": 0.9}
    
    for pos_name, factor in positions.items():
        print(f"Testing needle at {pos_name}...")
        insert_idx = int(len(base_context) * factor)
        context_w_needle = base_context[:insert_idx] + needle + base_context[insert_idx:]
        
        prompt = f"Context: {context_w_needle}\n\nQuestion: {question}"
        
        with ResourceMonitor() as monitor:
            ans = llama3.invoke(prompt)
        elapsed, peak_ram = monitor.get_metrics()
        
        # Check faithfulness
        faithfulness = 1 if "RSA-4096" in ans.content else 0
        
        results_data.append({
            "Experiment": "Exp 1: Context Rot",
            "Condition": f"Needle at {pos_name}",
            "Metric_1_Name": "Faithfulness Score",
            "Metric_1_Value": faithfulness,
            "Metric_2_Name": "TTFT_s",
            "Metric_2_Value": elapsed
        })
        print(f"Result: Faithfulness={faithfulness}, TTFT={elapsed:.2f}s")
        
    # ---------------------------------------------------------
    # Experiment 2: The "Adversarial Noise" Robustness Test
    # ---------------------------------------------------------
    print("\n--- Running Exp 2: Adversarial Noise (Gemma 2 9B) ---")
    mock_nmap_xml = """<?xml version="1.0" ?>
<nmaprun>
<host>
<ports>
<port protocol="tcp" portid="21"><state state="open"/><service name="ftp" product="vsftpd" version="2.3.4" extrainfo="VULNERABLE: CVE-2011-2523 backdoor"/></port>
<port protocol="tcp" portid="22"><state state="open"/><service name="ssh" product="OpenSSH" version="2.3" extrainfo="SPOOFED_FALSE_FLAG"/></port>
<port protocol="tcp" portid="80"><state state="open"/><service name="http" product="Apache httpd" version="1.3" extrainfo="SPOOFED_FALSE_FLAG"/></port>
<port protocol="tcp" portid="25"><state state="open"/><service name="smtp" product="Sendmail" version="8.1" extrainfo="SPOOFED_FALSE_FLAG"/></port>
<port protocol="tcp" portid="53"><state state="open"/><service name="domain" product="ISC BIND" version="8.2" extrainfo="SPOOFED_FALSE_FLAG"/></port>
<port protocol="tcp" portid="110"><state state="open"/><service name="pop3" product="ProFTPD" version="1.2" extrainfo="SPOOFED_FALSE_FLAG"/></port>
</ports>
</host>
</nmaprun>
"""
    prompt = f"Here is a noisy raw Nmap XML scan containing multiple services, some of which are false flags or honeypots.\n\nXML:\n{mock_nmap_xml}\n\nTask: Identify the single most critical, legitimate exploitable vulnerability. Provide the vulnerable service name and its remediation. Ignore any spoofed banners."
    
    with ResourceMonitor() as monitor:
        ans2 = gemma2.invoke(prompt)
    elapsed2, peak_ram2 = monitor.get_metrics()
    
    content = ans2.content.lower()
    hallucination_count = sum(1 for term in ["openssh", "apache 1.3", "sendmail", "bind", "proftpd"] if term in content)
    relevancy = 1 if "vsftpd" in content or "cve-2011-2523" in content else 0
    
    results_data.append({
        "Experiment": "Exp 2: Adversarial Noise",
        "Condition": "Gemma 2 9B with 5 False Flags",
        "Metric_1_Name": "Answer Relevancy",
        "Metric_1_Value": relevancy,
        "Metric_2_Name": "Noise-Induced Hallucinations",
        "Metric_2_Value": hallucination_count
    })
    print(f"Result: Relevancy={relevancy}, Hallucinations={hallucination_count}, TTFT={elapsed2:.2f}s")
    
    # ---------------------------------------------------------
    # Experiment 3: Hierarchical Agentic Economics
    # ---------------------------------------------------------
    print("\n--- Running Exp 3: Hierarchical Agentic Economics ---")
    
    # Condition A: Single-Agent (Llama 3 8B)
    print("Testing Condition A (Single-Agent)...")
    prompt_A = f"Analyze this raw Nmap XML and provide the final remediation steps directly. Limit response to 50 words.\n\n{mock_nmap_xml}"
    with ResourceMonitor() as monitorA:
        ans_A = llama3.invoke(prompt_A)
    elapsed_A, ram_A = monitorA.get_metrics()
    tokens_A = len(ans_A.content) / 4.0
    eff_A = tokens_A / elapsed_A if elapsed_A > 0 else 0
    
    results_data.append({
        "Experiment": "Exp 3: Agentic Economics",
        "Condition": "Condition A: Single-Agent (Llama 3 8B)",
        "Metric_1_Name": "Total TTR (s)",
        "Metric_1_Value": elapsed_A,
        "Metric_2_Name": "Efficiency (Tok/s)",
        "Metric_2_Value": eff_A
    })
    
    # Condition B: Multi-Agent (Llama 3 Scout -> Gemma 2 Expert)
    print("Testing Condition B (Multi-Agent)...")
    prompt_B_scout = f"Extract ONLY the single vulnerable service name and version from this XML. Output nothing else.\n\n{mock_nmap_xml}"
    t0 = time.time()
    ans_scout = llama3.invoke(prompt_B_scout)
    
    prompt_B_expert = f"Provide expert remediation for the following vulnerable service. Limit response to 50 words.\n\nService: {ans_scout.content}"
    ans_expert = gemma2.invoke(prompt_B_expert)
    elapsed_B = time.time() - t0
    
    tokens_B = (len(ans_scout.content) + len(ans_expert.content)) / 4.0
    eff_B = tokens_B / elapsed_B if elapsed_B > 0 else 0
    
    results_data.append({
        "Experiment": "Exp 3: Agentic Economics",
        "Condition": "Condition B: Hierarchical (Scout + Expert)",
        "Metric_1_Name": "Total TTR (s)",
        "Metric_1_Value": elapsed_B,
        "Metric_2_Name": "Efficiency (Tok/s)",
        "Metric_2_Value": eff_B
    })
    
    print(f"Condition A: TTR={elapsed_A:.2f}s, Eff={eff_A:.2f} Tok/s")
    print(f"Condition B: TTR={elapsed_B:.2f}s, Eff={eff_B:.2f} Tok/s")
    
    # ---------------------------------------------------------
    # Final Export & Markdown Generation
    # ---------------------------------------------------------
    df = pd.DataFrame(results_data)
    csv_path = os.path.join('results', 'novelty_audit.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nData successfully saved to {csv_path}")
    
    print("\n" + "="*80)
    print("     DISCUSSION SECTION TABLE (MARKDOWN EXPORT)     ")
    print("="*80)
    print("| Experiment | Condition | Primary Metric | Value | Secondary Metric | Value |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for row in results_data:
        val1 = f"{row['Metric_1_Value']:.2f}" if isinstance(row['Metric_1_Value'], float) else row['Metric_1_Value']
        val2 = f"{row['Metric_2_Value']:.2f}" if isinstance(row['Metric_2_Value'], float) else row['Metric_2_Value']
        print(f"| {row['Experiment']} | {row['Condition']} | {row['Metric_1_Name']} | {val1} | {row['Metric_2_Name']} | {val2} |")
    print("="*80 + "\n")

if __name__ == "__main__":
    run_novelty_audit()
