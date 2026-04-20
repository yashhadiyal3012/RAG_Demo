# End-to-End Pipeline, Modules, and Data Flow

## 1. End-to-End Pipeline Explanation

The implemented flow is:

User Query  
-> Query Embedding  
-> Vector Search (FAISS)  
-> Top-K Chunks Retrieved  
-> Prompt Augmentation  
-> Send to LLM (Groq)  
-> Final Answer

### Ingestion Pipeline

1. Loader scans `data/` for PDF/TXT/JSON.
2. Parser cleans noisy text and normalizes whitespace.
3. Chunker creates fixed-size, overlapping chunks.
4. Embeddings convert chunks to vectors.
5. FAISS stores vectors and metadata to local disk.

### Query Pipeline

1. User asks a question.
2. Query is vectorized by same embedding model.
3. FAISS returns top-k similar chunks.
4. Prompt is augmented with retrieved chunks.
5. Groq model generates grounded answer.

## 2. Visual Diagrams (ASCII)

### Pipeline Flow

```text
[File: PDF/TXT/JSON]
        |
        v
[Loader + Parser]
        |
        v
[Chunking]
        |
        v
[Embeddings]
        |
        v
[FAISS Vector DB]
```

### Query Flow

```text
[User Query]
     |
     v
[Query Embedding]
     |
     v
[FAISS Similarity Search]
     |
     v
[Top-K Context Chunks]
     |
     v
[Prompt Augmentation]
     |
     v
[Groq LLM]
     |
     v
[Final Answer]
```

### Sequence Diagram

```text
User -> CLI/API: ask(question)
CLI/API -> RAGPipeline: ask(question)
RAGPipeline -> FAISSStore: load index
RAGPipeline -> Retriever: similarity_search(question, k)
Retriever -> FAISS: nearest neighbors
FAISS -> Retriever: chunks
Retriever -> RAGPipeline: top-k chunks
RAGPipeline -> GroqClient: generate(question + context)
GroqClient -> Groq API: completion request
Groq API -> GroqClient: answer
GroqClient -> RAGPipeline: answer
RAGPipeline -> CLI/API: answer + retrieved chunks
CLI/API -> User: final response
```

## 3. Module-by-Module Explanation

### `app/ingestion/loader.py`

- Discovers supported files recursively.
- Uses `PyPDFLoader`, `TextLoader`, `JSONLoader`.
- Adds metadata such as `source`, `file_type`, `page_number`.

### `app/ingestion/parser.py`

- Cleans non-informative patterns and whitespace noise.
- Preserves metadata while normalizing text.

### `app/ingestion/chunker.py`

- Uses `RecursiveCharacterTextSplitter`.
- Implements fixed-size + overlap chunking.

### `app/ingestion/embedding.py`

- Configurable embedding provider factory.
- Supports sentence-transformers or OpenAI embeddings.

### `app/vectorstore/faiss_store.py`

- Builds FAISS from chunks.
- Saves/loads index locally for persistence.

### `app/retrieval/retriever.py`

- Executes top-k similarity retrieval from FAISS.

### `app/llm/groq_client.py`

- Wraps Groq model calls.
- Builds grounded prompt using retrieved context.

### `app/pipeline/rag_pipeline.py`

- Orchestrates ingestion and query pipelines end-to-end.

### `main.py`

- CLI for ingest, ask, and demo commands.

## 4. Example Input and Output

### Ingest

Input:

```text
python main.py ingest --reindex
```

Output shape:

```text
Indexed 152 chunks successfully.
```

### Ask

Input:

```text
python main.py ask "What is the main idea of this document?" --show-context --top-k 4
```

Output shape:

```text
Retrieved Chunks:
[1] ...
[2] ...
[3] ...
[4] ...

Final Answer:
The main idea of the document is ...
```

## 5. Re-indexing and Operations

- Use `ingest --reindex` after changing files in `data/`.
- Tune `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, `RAG_TOP_K` in `.env`.
- Enable `LOG_LEVEL=DEBUG` for diagnostics.
