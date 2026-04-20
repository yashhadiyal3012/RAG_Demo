# RAG Concepts: Simple + Technical

## 1. What Is RAG?

Retrieval-Augmented Generation (RAG) is a pattern where an LLM is given external, relevant context at question time.

Simple view:

- LLM alone guesses from training memory.
- RAG first looks up relevant facts from your documents.
- Then LLM answers using those retrieved facts.

Technical view:

- Documents are embedded into vector space.
- A vector index (FAISS) stores chunk vectors.
- Query is embedded into the same space.
- Nearest chunks are retrieved by similarity.
- Retrieved chunks are injected into prompt context.

## 2. Why Chunking Is Required

Large documents exceed context windows and reduce retrieval precision.

Chunking helps by:

- Keeping unit size semantically coherent.
- Improving nearest-neighbor granularity.
- Reducing irrelevant context injection.

Overlap chunking prevents boundary loss, where key facts split across two chunks could be missed.

## 3. How Embeddings Represent Text

Embeddings map text to dense numeric vectors.

- Semantically similar text maps to nearby vectors.
- Dissimilar text maps farther apart.

If $e_q$ is query embedding and $e_d$ is document embedding, similarity can be measured via cosine:

$$
\cos(\theta) = \frac{e_q \cdot e_d}{\|e_q\|\|e_d\|}
$$

Higher cosine similarity means closer semantic relation.

## 4. How Vector Search Works (Cosine Similarity)

Steps:

1. Embed all chunks once during ingestion.
2. Store vectors in FAISS index.
3. Embed user query at runtime.
4. Compute nearest neighbors to query vector.
5. Return top-k chunks for prompt augmentation.

FAISS is optimized for fast approximate or exact nearest-neighbor search over large vector sets.

## 5. Common Mistakes in RAG

- Chunk size too large (retrieval noise).
- Chunk size too small (context fragmentation).
- No overlap (lost facts at chunk boundaries).
- Top-k too high (prompt pollution).
- Missing metadata tracking (weak observability).
- Skipping re-index when source docs change.
- Trusting generated answer even when context is insufficient.

## 6. Trade-offs

### Chunk Size

- Larger: better local completeness, worse precision.
- Smaller: better precision, may lose local narrative.

### Top-k

- Higher: more recall, higher latency/token cost.
- Lower: faster and cheaper, risk of missing context.

### Embeddings

- Local sentence-transformers: lower cost, fully offline.
- API embeddings: often stronger quality, higher cost and dependency.

### Latency

Total latency is approximately:

$$
T_{total} \approx T_{embed\_query} + T_{vector\_search} + T_{llm\_generation}
$$

LLM generation is usually dominant.
