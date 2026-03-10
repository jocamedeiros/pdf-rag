---
name: pdf-rag
description: >
  Use this skill when the user asks to "index a PDF", "add a document to my knowledge base",
  "search my documents", "ask about my PDFs", "what does my document say about X",
  "upload PDF for RAG", "query my knowledge base", or any question that should be
  answered from personal PDF documents previously indexed.
version: 1.0.0
tools: Bash, Read, Write
requirements:
  - python3
metadata:
  openclaw:
    emoji: "🦞📄"
    requires:
      bins:
        - python3
        - pip3
---

# PDF RAG Skill

Personal knowledge base with semantic search over your PDF documents.
Uses ChromaDB (local vector database) + sentence-transformers for embeddings.
All data stays on your machine — no external API needed for indexing.

## Setup (run once)

Before using this skill for the first time, run:

```bash
python3 ~/.openclaw/skills/pdf-rag/scripts/setup.py
```

This installs dependencies and creates the vector database at `~/.openclaw/skills/pdf-rag/vectordb/`.

## Instructions

### Indexing a PDF

When the user sends a PDF file or a local path and asks to "index", "add", or "ingest" it:

1. Confirm the file path with the user.
2. Run the ingest script:
   ```bash
   python3 ~/.openclaw/skills/pdf-rag/scripts/ingest.py "<absolute_path_to_pdf>"
   ```
3. Report how many chunks were indexed and from which file.
4. Confirm it's ready to query.

### Querying the knowledge base

When the user asks a question that should be answered from their documents:

1. Run the query script:
   ```bash
   python3 ~/.openclaw/skills/pdf-rag/scripts/query.py "<user question>" --top_k 5
   ```
2. Read the returned JSON: it contains `chunks` (list of relevant passages) and `sources` (file names + page numbers).
3. Synthesize a clear, direct answer based ONLY on the returned chunks.
4. Always cite the source: mention the document name and page number at the end of your answer.
5. If no relevant chunks are found (score below threshold), say so honestly — do not hallucinate.

### Listing indexed documents

When the user asks "what documents have I indexed?" or "list my knowledge base":

```bash
python3 ~/.openclaw/skills/pdf-rag/scripts/query.py --list
```

### Removing a document

When the user asks to "remove", "delete", or "forget" a document:

```bash
python3 ~/.openclaw/skills/pdf-rag/scripts/ingest.py --delete "<document_name>"
```

## Rules

- **Never answer from your general knowledge** when the user explicitly asks about their documents. If the chunks don't contain the answer, say so.
- **Always show the source** (filename + page) for every answer.
- **Never re-index** a document that is already in the database unless the user explicitly asks for a refresh with `--refresh`.
- If the ingest script fails, show the exact error and suggest checking the file path or running setup again.
- Never delete the vectordb folder without explicit user confirmation.
- Keep answers concise — summarize chunks, don't dump raw text at the user.

## Additional Resources

- **`references/setup.md`** — Manual setup and troubleshooting
- **`references/advanced.md`** — Hybrid search, reranking, and chunking strategies
- **`scripts/ingest.py`** — PDF ingestion pipeline
- **`scripts/query.py`** — Semantic search and retrieval
- **`scripts/setup.py`** — One-time dependency installer
