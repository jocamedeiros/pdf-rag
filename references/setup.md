# Setup & Troubleshooting — pdf-rag

## Installation

```bash
# 1. Copy skill to your OpenClaw skills folder
cp -r pdf-rag ~/.openclaw/skills/

# 2. Run setup (installs deps + initializes DB)
python3 ~/.openclaw/skills/pdf-rag/scripts/setup.py
```

## File Locations

| Path | Purpose |
|---|---|
| `~/.openclaw/skills/pdf-rag/` | Skill root |
| `~/.openclaw/skills/pdf-rag/vectordb/` | ChromaDB persistent storage |
| `~/.openclaw/skills/pdf-rag/scripts/` | Python scripts |

## Manual Testing

```bash
# Index a PDF
python3 ~/.openclaw/skills/pdf-rag/scripts/ingest.py ~/Documents/contract.pdf

# Query
python3 ~/.openclaw/skills/pdf-rag/scripts/query.py "What are the payment terms?"

# List indexed docs
python3 ~/.openclaw/skills/pdf-rag/scripts/query.py --list

# Remove a doc
python3 ~/.openclaw/skills/pdf-rag/scripts/ingest.py --delete "contract.pdf"

# Re-index (after updating the PDF)
python3 ~/.openclaw/skills/pdf-rag/scripts/ingest.py ~/Documents/contract.pdf --refresh
```

## Common Errors

### `No module named 'chromadb'`
Run `python3 ~/.openclaw/skills/pdf-rag/scripts/setup.py` again.

### `No text extracted. Is this a scanned PDF?`
Your PDF is image-based. You need OCR first:
```bash
pip install ocrmypdf
ocrmypdf input.pdf input_ocr.pdf
python3 ingest.py input_ocr.pdf
```

### Embeddings are slow
On first run, the model downloads ~90MB. Subsequent runs are fast (loaded from cache at `~/.cache/huggingface/`).

### Results feel irrelevant
Adjust `MIN_SCORE` in `query.py` (default `0.30`). Lower = more results but noisier. Higher = stricter.

### ChromaDB corruption
```bash
rm -rf ~/.openclaw/skills/pdf-rag/vectordb/
python3 ~/.openclaw/skills/pdf-rag/scripts/setup.py
# Then re-ingest your PDFs
```

## Resource Usage

- Embedding model: ~90MB disk, ~200MB RAM during encoding
- ChromaDB: grows with documents (~1KB per chunk on disk)
- No GPU required — runs on CPU
