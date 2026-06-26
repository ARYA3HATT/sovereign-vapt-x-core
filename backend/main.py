import os
import json
import logging
import nmap
import requests
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import tempfile

from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="VAPT-X Orchestrator")

# CORS setup for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AuditRequest(BaseModel):
    target_ip: str

class ReportRequest(BaseModel):
    scan_raw: str
    remediation: str

def execute_nmap_scan(target_ip: str) -> str:
    """Performs a fast port and service scan."""
    nm = nmap.PortScanner()
    logger.info(f"Starting nmap scan for {target_ip}")
    try:
        nm.scan(target_ip, arguments='-sV --top-ports 50')
        scan_output = []
        for host in nm.all_hosts():
            scan_output.append(f"Host : {host} ({nm[host].hostname()})")
            scan_output.append(f"State : {nm[host].state()}")
            for proto in nm[host].all_protocols():
                scan_output.append(f"----------")
                scan_output.append(f"Protocol : {proto}")
                
                lport = nm[host][proto].keys()
                for port in sorted(lport):
                    state = nm[host][proto][port]['state']
                    name = nm[host][proto][port]['name']
                    product = nm[host][proto][port].get('product', '')
                    version = nm[host][proto][port].get('version', '')
                    scan_output.append(f"port : {port}\tstate : {state}\tname : {name}\tproduct: {product} {version}")
        
        if not scan_output:
            return "No open ports found or host is down."
            
        return "\n".join(scan_output)
    except Exception as e:
        logger.error(f"Nmap scan failed: {e}")
        return f"Nmap execution error: {e}"

def query_knowledge_vault(scan_context: str) -> str:
    """Retrieves top 3 relevant security contexts from ChromaDB."""
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        chroma_path = os.path.join(base_dir, "..", "chroma_db_advanced")
        
        logger.info(f"Connecting to Vector Vault at {chroma_path}")
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = Chroma(persist_directory=chroma_path, embedding_function=embeddings)
        
        docs = vectorstore.similarity_search(scan_context, k=3)
        
        if not docs:
            return ""
            
        context_parts = []
        for i, doc in enumerate(docs[:3]):
            context_parts.append(f"--- Vault Context [{i+1}] ---\n{doc.page_content}")
            
        return "\n\n".join(context_parts)
    except Exception as e:
        logger.error(f"Vault query failed (graceful fallback): {e}")
        return ""

@app.post("/api/audit")
def perform_audit(request: AuditRequest):
    target_ip = request.target_ip
    
    # 1. Active Scan
    scan_raw = execute_nmap_scan(target_ip)
    
    # 2. RAG Engine Query
    vault_context = query_knowledge_vault(scan_raw)
    
    # 3. LLM Orchestration
    system_prompt = (
        "You are VAPT-X, a strict, zero-egress autonomous vulnerability auditor. "
        "Analyze the provided Nmap scan results. If provided, incorporate the Vault Context to enhance your analysis. "
        "Provide factual, step-by-step remediation strategies. "
        "DO NOT use conversational filler. Provide only actionable security recommendations."
    )
    
    user_prompt = f"### Nmap Scan Results ###\n{scan_raw}\n\n### Vault Context ###\n{vault_context}"
    
    payload = {
        "model": "llama3",
        "prompt": f"System: {system_prompt}\n\nUser: {user_prompt}",
        "stream": False
    }
    
    try:
        response = requests.post("http://localhost:11434/api/generate", json=payload, timeout=120)
        response.raise_for_status()
        remediation = response.json().get("response", "No response generated.")
    except Exception as e:
        logger.error(f"Ollama API failed: {e}")
        remediation = f"LLM generation failed. Is Ollama running on port 11434? Error: {e}"
        
    return {
        "scan_raw": scan_raw,
        "remediation": remediation
    }

@app.post("/api/report")
def generate_report(request: ReportRequest):
    try:
        # Create a temporary PDF file
        fd, temp_path = tempfile.mkstemp(suffix=".pdf")
        os.close(fd)
        
        doc = SimpleDocTemplate(temp_path, pagesize=letter)
        styles = getSampleStyleSheet()
        story = []
        
        # Title
        title_style = styles['Title']
        story.append(Paragraph("VAPT-X Autonomous Audit Report", title_style))
        story.append(Spacer(1, 12))
        
        # Scan Results
        heading_style = styles['Heading2']
        body_style = styles['Normal']
        code_style = ParagraphStyle('Code', parent=styles['Code'], wordWrap='CJK')
        
        story.append(Paragraph("Raw Scan Data", heading_style))
        story.append(Spacer(1, 6))
        # Replacing newlines with <br/> for ReportLab
        scan_text = request.scan_raw.replace('\n', '<br/>')
        story.append(Paragraph(scan_text, code_style))
        story.append(Spacer(1, 12))
        
        # Remediation
        story.append(Paragraph("Remediation Strategy", heading_style))
        story.append(Spacer(1, 6))
        
        rem_text = request.remediation.replace('\n', '<br/>')
        story.append(Paragraph(rem_text, body_style))
        
        doc.build(story)
        
        return FileResponse(temp_path, media_type='application/pdf', filename='vapt-x-report.pdf')
    except Exception as e:
        logger.error(f"Report generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
