#!/usr/bin/env python3
"""
pdf-rag setup script — run once before first use.
Installs Python dependencies and initializes the ChromaDB collection.
"""

import subprocess
import sys
import os
from pathlib import Path

SKILL_DIR = Path(__file__).parent.parent
VECTORDB_DIR = SKILL_DIR / "vectordb"
REQUIREMENTS = [
    "chromadb>=0.5.0",
    "sentence-transformers>=3.0.0",
    "pymupdf>=1.24.0",       # fitz — robust PDF extraction
    "langchain-text-splitters>=0.2.0",
    "rich>=13.0.0",          # pretty CLI output
]

def run(cmd, desc=""):
    print(f"  → {desc or cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ✗ Error: {result.stderr.strip()}")
        sys.exit(1)
    return result.stdout.strip()

def main():
    print("\n🦞 pdf-rag — Setup\n")

    # Install dependencies
    print("📦 Installing dependencies...")
    for pkg in REQUIREMENTS:
        run(f"{sys.executable} -m pip install '{pkg}' -q", pkg)
    print("  ✓ All dependencies installed\n")

    # Create vectordb directory
    VECTORDB_DIR.mkdir(parents=True, exist_ok=True)
    print(f"📁 VectorDB path: {VECTORDB_DIR}\n")

    # Initialize ChromaDB collection to confirm it works
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(VECTORDB_DIR))
        collection = client.get_or_create_collection(
            name="pdf_rag",
            metadata={"hnsw:space": "cosine"}
        )
        count = collection.count()
        print(f"✅ ChromaDB initialized. Documents in collection: {count}")
    except Exception as e:
        print(f"✗ ChromaDB init failed: {e}")
        sys.exit(1)

    # Warm up embedding model (downloads on first run)
    print("\n🔄 Warming up embedding model (may download ~90MB on first run)...")
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        _ = model.encode(["warmup"], show_progress_bar=False)
        print("  ✓ Embedding model ready\n")
    except Exception as e:
        print(f"  ✗ Embedding model failed: {e}")
        sys.exit(1)

    print("🎉 Setup complete! You can now ingest PDFs with:")
    print(f"   python3 {SKILL_DIR}/scripts/ingest.py <path/to/file.pdf>\n")

if __name__ == "__main__":
    main()
