import os
import glob
import datetime

def check_vector_dbs():
    print("=== Vector Database Audit ===")
    # Assumes script is run from backend/ or backend/utils/
    # backend_dir is /Users/priyanshu/AURA/backend
    script_dir = os.path.dirname(os.path.abspath(__file__))
    backend_dir = os.path.dirname(script_dir)
    
    db_dirs = [
        "../chroma_db",
        "../chroma_db_advanced",
        "../chroma_db_bge",
        "../chroma_db_cyber",
        "../chroma_db_owasp_only"
    ]
    
    try:
        import chromadb
        HAS_CHROMA = True
    except ImportError:
        HAS_CHROMA = False
        print("[!] chromadb library not found. Cannot inspect vector databases deeply.")

    for db_dir in db_dirs:
        path = os.path.normpath(os.path.join(backend_dir, db_dir))
        if not os.path.exists(path):
            print(f"[X] {db_dir} - Not found")
            continue
            
        if not HAS_CHROMA:
            print(f"[✓] {db_dir} - Directory exists, but chromadb is not installed.")
            continue
            
        try:
            client = chromadb.PersistentClient(path=path)
            collections = client.list_collections()
            if not collections:
                print(f"[!] {db_dir} - Found, but no collections inside.")
                continue
                
            print(f"[✓] {db_dir} - Found. Collections: {len(collections)}")
            for col_obj in collections:
                col_name = col_obj.name if hasattr(col_obj, 'name') else col_obj
                collection = client.get_collection(name=col_name)
                count = collection.count()
                print(f"    - Collection '{col_name}': {count} chunks/vectors")
                
                if count > 0:
                    peek_data = collection.peek(limit=3)
                    metadatas = peek_data.get('metadatas', [])
                    if metadatas:
                        for i, meta in enumerate(metadatas):
                            if meta:
                                meta_str = str(meta)
                                # Check for specific diagnostic terms
                                if "LLM-generated context" in meta_str or "Raw technical text" in meta_str:
                                    print(f"      Chunk {i+1} meta info: Contains 'LLM-generated context' or 'Raw technical text'")
                                else:
                                    # Just show a preview of metadata keys/values
                                    print(f"      Chunk {i+1} meta preview: {meta}")
                            else:
                                print(f"      Chunk {i+1} meta preview: None")
                    else:
                        print("      No metadata available for first 3 chunks.")
                        
        except Exception as e:
            print(f"[!] {db_dir} - Error reading database: {e}")

def check_document_sources():
    print("\n=== Document Source Audit ===")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    backend_dir = os.path.dirname(script_dir)
    docs_dir = os.path.join(backend_dir, "docs")
    
    if not os.path.exists(docs_dir):
        print(f"[X] docs/ folder not found at {docs_dir}")
        return
        
    ext_counts = {".md": 0, ".pdf": 0, ".txt": 0, "other": 0}
    total_files = 0
    
    for root, _, files in os.walk(docs_dir):
        for file in files:
            # Ignore hidden files
            if file.startswith('.'):
                continue
            total_files += 1
            ext = os.path.splitext(file)[1].lower()
            if ext in ext_counts:
                ext_counts[ext] += 1
            else:
                ext_counts["other"] += 1
                
    print(f"[✓] docs/ folder found. Total tracked files: {total_files}")
    for ext, count in ext_counts.items():
        if count > 0:
            print(f"    - {ext} files: {count}")

def check_script_integrity():
    print("\n=== Script Integrity Check ===")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    backend_dir = os.path.dirname(script_dir)
    
    scripts_to_check = [
        "services/nvd_fetch.py",
        "services/ingestion_service.py",
        "evals/score_final_champion.py"
    ]
    
    for script in scripts_to_check:
        path = os.path.join(backend_dir, script)
        if os.path.exists(path):
            mtime = os.path.getmtime(path)
            dt = datetime.datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M:%S')
            print(f"[✓] {script} - Exists (Last Modified: {dt})")
        else:
            print(f"[X] {script} - Not found")

if __name__ == "__main__":
    print("Running System State Check...")
    print("-----------------------------")
    check_vector_dbs()
    check_document_sources()
    check_script_integrity()
    print("\nStatus Report Complete.")
