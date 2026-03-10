#!/usr/bin/env python3
"""
pdf-rag ingest.py — Index PDFs into ChromaDB.

Usage:
  python3 ingest.py <path/to/file.pdf>          # Index a PDF
  python3 ingest.py <path/to/file.pdf> --refresh # Re-index (replaces existing)
  python3 ingest.py --delete <document_name>     # Remove a document from the DB
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from datetime import datetime

# ── Paths ─────────────────────────────────────────────────────────────────────
SKILL_DIR = Path(__file__).parent.parent
VECTORDB_DIR = SKILL_DIR / "vectordb"

# ── Config ────────────────────────────────────────────────────────────────────
EMBED_MODEL = "all-MiniLM-L6-v2"   # ~90MB, runs locally, no API needed
CHUNK_SIZE = 800                    # characters
CHUNK_OVERLAP = 150                 # characters — ~20% overlap


def get_chroma_collection():
    import chromadb
    client = chromadb.PersistentClient(path=str(VECTORDB_DIR))
    return client.get_or_create_collection(
        name="pdf_rag",
        metadata={"hnsw:space": "cosine"}
    )


def extract_text_from_pdf(pdf_path: Path) -> list[dict]:
    """Extract text page by page using PyMuPDF (fitz)."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        print("ERROR: PyMuPDF not found. Run setup.py first.", file=sys.stderr)
        sys.exit(1)

    pages = []
    doc = fitz.open(str(pdf_path))
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:  # skip empty pages
            pages.append({"page": page_num, "text": text})
    doc.close()
    return pages


def split_into_chunks(pages: list[dict], doc_name: str) -> list[dict]:
    """Split page texts into overlapping chunks with metadata."""
    chunks = []
    for page_data in pages:
        text = page_data["text"]
        page_num = page_data["page"]

        # Simple character-based chunking with overlap
        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunk_id = hashlib.md5(
                    f"{doc_name}:p{page_num}:s{start}".encode()
                ).hexdigest()
                chunks.append({
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        "source": doc_name,
                        "page": page_num,
                        "char_start": start,
                        "indexed_at": datetime.now().isoformat(),
                    }
                })
            start = end - CHUNK_OVERLAP
    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate embeddings with sentence-transformers."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("ERROR: sentence-transformers not found. Run setup.py first.", file=sys.stderr)
        sys.exit(1)

    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)
    return embeddings.tolist()


def ingest(pdf_path: Path, refresh: bool = False):
    if not pdf_path.exists():
        print(f"ERROR: File not found: {pdf_path}", file=sys.stderr)
        sys.exit(1)

    doc_name = pdf_path.name
    collection = get_chroma_collection()

    # Check if already indexed
    existing = collection.get(where={"source": doc_name})
    if existing["ids"] and not refresh:
        print(json.dumps({
            "status": "already_indexed",
            "document": doc_name,
            "chunks": len(existing["ids"]),
            "message": f"'{doc_name}' is already indexed ({len(existing['ids'])} chunks). Use --refresh to re-index."
        }))
        return

    # Remove old chunks if refreshing
    if existing["ids"] and refresh:
        collection.delete(where={"source": doc_name})
        print(f"  Removed {len(existing['ids'])} old chunks.", file=sys.stderr)

    # Extract text
    print(f"  Extracting text from {doc_name}...", file=sys.stderr)
    pages = extract_text_from_pdf(pdf_path)
    if not pages:
        print(json.dumps({"status": "error", "message": "No text extracted. Is this a scanned PDF?"}))
        sys.exit(1)

    # Chunk
    print(f"  Splitting into chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...", file=sys.stderr)
    chunks = split_into_chunks(pages, doc_name)
    print(f"  Generated {len(chunks)} chunks from {len(pages)} pages.", file=sys.stderr)

    # Embed
    print("  Generating embeddings...", file=sys.stderr)
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)

    # Store
    print("  Storing in ChromaDB...", file=sys.stderr)
    collection.add(
        ids=[c["id"] for c in chunks],
        embeddings=embeddings,
        documents=texts,
        metadatas=[c["metadata"] for c in chunks],
    )

    result = {
        "status": "success",
        "document": doc_name,
        "pages_extracted": len(pages),
        "chunks_indexed": len(chunks),
        "total_docs_in_db": collection.count(),
        "vectordb_path": str(VECTORDB_DIR),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


def delete_document(doc_name: str):
    collection = get_chroma_collection()
    existing = collection.get(where={"source": doc_name})
    if not existing["ids"]:
        print(json.dumps({"status": "not_found", "document": doc_name}))
        return
    collection.delete(where={"source": doc_name})
    print(json.dumps({
        "status": "deleted",
        "document": doc_name,
        "chunks_removed": len(existing["ids"]),
    }))


def main():
    parser = argparse.ArgumentParser(description="pdf-rag ingestion pipeline")
    parser.add_argument("pdf_path", nargs="?", help="Path to PDF file")
    parser.add_argument("--refresh", action="store_true", help="Re-index even if already present")
    parser.add_argument("--delete", metavar="DOC_NAME", help="Remove a document by name")
    args = parser.parse_args()

    if args.delete:
        delete_document(args.delete)
    elif args.pdf_path:
        ingest(Path(args.pdf_path).expanduser().resolve(), refresh=args.refresh)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
