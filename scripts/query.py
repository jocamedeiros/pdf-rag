#!/usr/bin/env python3
"""
pdf-rag query.py — Semantic search over indexed PDFs.

Usage:
  python3 query.py "What is the refund policy?"          # Query
  python3 query.py "When was the contract signed?" --top_k 3
  python3 query.py --list                                 # List indexed documents
"""

import argparse
import json
import sys
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
SKILL_DIR = Path(__file__).parent.parent
VECTORDB_DIR = SKILL_DIR / "vectordb"

# ── Config ────────────────────────────────────────────────────────────────────
EMBED_MODEL = "all-MiniLM-L6-v2"
MIN_SCORE = 0.30          # Cosine similarity threshold (0–1). Below = not relevant.
DEFAULT_TOP_K = 5


def get_chroma_collection():
    try:
        import chromadb
    except ImportError:
        print("ERROR: chromadb not found. Run setup.py first.", file=sys.stderr)
        sys.exit(1)

    if not VECTORDB_DIR.exists():
        print("ERROR: VectorDB not found. Run setup.py and ingest at least one PDF first.", file=sys.stderr)
        sys.exit(1)

    client = chromadb.PersistentClient(path=str(VECTORDB_DIR))
    return client.get_or_create_collection(
        name="pdf_rag",
        metadata={"hnsw:space": "cosine"}
    )


def embed_query(text: str) -> list[float]:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("ERROR: sentence-transformers not found. Run setup.py first.", file=sys.stderr)
        sys.exit(1)

    model = SentenceTransformer(EMBED_MODEL)
    return model.encode([text], show_progress_bar=False)[0].tolist()


def query(question: str, top_k: int = DEFAULT_TOP_K, source_filter: str | None = None):
    collection = get_chroma_collection()

    if collection.count() == 0:
        print(json.dumps({
            "status": "empty",
            "message": "No documents indexed yet. Use ingest.py to add PDFs.",
            "chunks": [],
            "sources": [],
        }))
        return

    # Embed the question
    q_embedding = embed_query(question)

    # Build optional filter
    where = {"source": source_filter} if source_filter else None

    # Query ChromaDB
    results = collection.query(
        query_embeddings=[q_embedding],
        n_results=min(top_k, collection.count()),
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    seen_sources = {}

    for doc, meta, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        # ChromaDB cosine distance → similarity
        similarity = 1 - distance

        if similarity < MIN_SCORE:
            continue  # skip low-relevance chunks

        source = meta.get("source", "unknown")
        page = meta.get("page", "?")

        chunks.append({
            "text": doc,
            "source": source,
            "page": page,
            "score": round(similarity, 4),
        })

        # Collect unique sources
        if source not in seen_sources:
            seen_sources[source] = []
        if page not in seen_sources[source]:
            seen_sources[source].append(page)

    # Format sources for citation
    sources = [
        {"file": src, "pages": sorted(pages)}
        for src, pages in seen_sources.items()
    ]

    output = {
        "status": "ok" if chunks else "no_results",
        "question": question,
        "top_k": top_k,
        "chunks_returned": len(chunks),
        "chunks": chunks,
        "sources": sources,
    }

    if not chunks:
        output["message"] = (
            "No relevant content found. "
            f"Minimum similarity threshold is {MIN_SCORE}. "
            "Try rephrasing or index more documents."
        )

    print(json.dumps(output, ensure_ascii=False, indent=2))


def list_documents():
    collection = get_chroma_collection()
    total = collection.count()

    if total == 0:
        print(json.dumps({"status": "empty", "documents": [], "total_chunks": 0}))
        return

    # Get all metadata to extract unique sources
    all_items = collection.get(include=["metadatas"])
    sources: dict[str, dict] = {}

    for meta in all_items["metadatas"]:
        src = meta.get("source", "unknown")
        if src not in sources:
            sources[src] = {"chunks": 0, "pages": set(), "indexed_at": meta.get("indexed_at", "?")}
        sources[src]["chunks"] += 1
        sources[src]["pages"].add(meta.get("page", 0))

    docs = [
        {
            "file": src,
            "chunks": data["chunks"],
            "pages_indexed": len(data["pages"]),
            "indexed_at": data["indexed_at"],
        }
        for src, data in sorted(sources.items())
    ]

    print(json.dumps({
        "status": "ok",
        "total_chunks": total,
        "document_count": len(docs),
        "documents": docs,
    }, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="pdf-rag semantic search")
    parser.add_argument("question", nargs="?", help="Question to search for")
    parser.add_argument("--top_k", type=int, default=DEFAULT_TOP_K, help="Number of chunks to return")
    parser.add_argument("--source", help="Filter to a specific document (by filename)")
    parser.add_argument("--list", action="store_true", help="List all indexed documents")
    args = parser.parse_args()

    if args.list:
        list_documents()
    elif args.question:
        query(args.question, top_k=args.top_k, source_filter=args.source)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
