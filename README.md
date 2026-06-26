# Sovereign VAPT-X: Local, Zero-Egress Vulnerability Assessment Pipeline

[![FastAPI](https://img.shields.io/badge/FastAPI-0.136.1-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18.x-61DAFB.svg)](https://react.dev/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5.23-orange.svg)](https://www.trychroma.com/)

An enterprise-grade, fully local, zero-egress automated vulnerability assessment pipeline designed to operate within strict air-gapped compliance environments (HIPAA, PCI-DSS, NIST SP 800-171). 

This repository provides the complete functioning full-stack application (FastAPI backend + React/Vite/Tailwind frontend) along with our entire suite of core and experimental vector stores for open-source benchmarking and research replication.

---

## 🛠️ System Architecture

The pipeline processes tracking telemetry locally across four zero-trust layers:
1. **Ingestion Layer:** FastAPI REST endpoint that takes raw network scanner telemetry (Nmap XML), extracts service banners, and sanitizes syntax noise into an immutable JSON schema.
2. **Retrieval Layer:** Localized ChromaDB vector store running a hierarchical Parent-Child retrieval configuration ($400$-character child chunks, $2,000$-character parent documents) to decouple search precision from generation context payload.
3. **Generation Layer:** Localized quantized edge inference executed deterministically (temperature = 0) via an Ollama pipeline using `llama3:8b` and `gemma2:9b`.
4. **Interface Layer:** A single-page React application for real-time audit visualization, telemetry uploads, and localized Markdown/PDF report rendering.

---

## 🗄️ Vector Database Directory (Replication & Experimentation)

We have packaged all of our production and experimental vector stores inside the `vector_vault/` directory. If you wish to swap databases to run your own ablation profiles, modify the database path variables inside `backend/main.py`:

* **`chroma_db_advanced/` (Active Production Vault):** Our champion architecture. It contains 5,493 high-fidelity semantic child chunks embedded using `all-MiniLM-L6-v2` (384 dimensions), mapping directly to parent OWASP Top 10 (2025) and NVD CVE context tokens.
* **`chroma_db_tight/` & `chroma_db_owasp_only/`:** Specialized experimental collections tracking hyper-focused chunk geometries ($400$-character bounds / $50$-character overlaps) and localized OWASP specifications respectively.
* **`chroma_db/`:** A lightweight naive collection baseline used during early-stage infrastructure verification runs.
* **`chroma_db_bge/` & `chroma_db_cyber/`:** Expansion matrices built using dense `BAAI-BGE` and domain-specific cybersecurity transformer models. *Note: These require configuring a 768-dimensional embedding space inside your ingestion scripts, as they will throw parsing faults under 384-dimensional models.*

---

## 🚀 Local Deployment Guide

### 1. Model Asset Prerequisites
Ensure you have [Ollama](https://ollama.ai) installed. Fetch the quantized model weights required by the local reasoning agents:
```bash
ollama pull llama3:latest
ollama pull gemma2:latest
```

### 2. Launch the FastAPI Backend
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```
The endpoint documentation will be available interactively at http://127.0.0.1:8000/docs.

### 3. Launch the React Frontend
In a separate terminal tab, initialize the Vite development server:
```bash
cd frontend
npm install
npm run dev -- --port 8080
```
Open your browser and navigate to: http://localhost:8080

---

## ⚖️ License
Distributed under the MIT License. See `LICENSE` for more information.
