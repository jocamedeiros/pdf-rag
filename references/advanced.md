# Advanced RAG Techniques — pdf-rag

## Improving Result Quality

### 1. Hybrid Search (Semantic + BM25)

Combine dense vector search with keyword search for better results on technical terms.

```python
# Install rank-bm25
pip install rank-bm25

from rank_bm25 import BM25Okapi

def hybrid_search(query, dense_results, all_docs, alpha=0.5):
    """Alpha: 0=pure BM25, 1=pure semantic."""
    tokenized_corpus = [doc.split() for doc in all_docs]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(query.split())
    # Combine: final_score = alpha * semantic + (1-alpha) * bm25
    ...
```

**When to use:** Documents with lots of acronyms, product codes, or jargon (e.g., legal contracts, technical manuals).

### 2. Cross-Encoder Reranking

After retrieving top-K chunks, rerank them with a more powerful model.

```python
pip install sentence-transformers

from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(query, chunks, top_n=3):
    pairs = [(query, chunk["text"]) for chunk in chunks]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, chunks), reverse=True)
    return [chunk for _, chunk in ranked[:top_n]]
```

**When to use:** When precision matters more than speed (e.g., contracts, compliance documents).

### 3. Parent-Child Chunking

Store small chunks for retrieval but return their parent (larger) chunk to the LLM for context.

```python
# Small child chunks for retrieval (200 chars)
# Large parent chunks for synthesis (800 chars)
# Store parent_id in metadata
metadata = {
    "source": doc_name,
    "page": page_num,
    "parent_id": parent_chunk_id,  # ← reference to full context
}
```

**When to use:** Documents with hierarchical structure (chapters → sections → paragraphs).

### 4. Adjusting Chunk Size

| Document Type | Recommended Chunk Size | Overlap |
|---|---|---|
| Legal/Contracts | 512 chars | 100 |
| Technical Docs | 800 chars | 150 |
| Books/Narratives | 1200 chars | 200 |
| FAQ / Q&A | 256 chars | 50 |

Edit `CHUNK_SIZE` and `CHUNK_OVERLAP` in `ingest.py`.

### 5. Query Expansion (HyDE)

Generate a hypothetical answer first, then use it as the search query.

```python
# Instead of embedding the raw question:
#   q = "What is the refund policy?"
# Generate a hypothetical answer and embed that:
#   hyp = "The refund policy states that customers can return..."
# This closes the gap between question and answer embedding spaces.
```

**When to use:** Queries that are vague or very short.

## Scaling Up

### Switching to a Better Embedding Model

Replace `all-MiniLM-L6-v2` in both scripts with a larger model:

| Model | Size | Quality | Speed |
|---|---|---|---|
| `all-MiniLM-L6-v2` | 90MB | Good | Fast |
| `all-mpnet-base-v2` | 420MB | Better | Medium |
| `BAAI/bge-large-en-v1.5` | 1.3GB | Best | Slow |

### Using OpenAI Embeddings (optional)

```python
import openai
def embed_texts(texts):
    response = openai.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )
    return [e.embedding for e in response.data]
```

Cost: ~$0.02 per 1M tokens. Very fast. Requires API key.

### Multiple Collections

Index different document sets into separate ChromaDB collections:

```python
collection = client.get_or_create_collection(name="work_docs")
collection = client.get_or_create_collection(name="personal_docs")
```

Then expose `--collection` flag in the CLI.
