# Conventional RAG Chatbot

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-frontend-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-orchestration-1C3C3C)](https://python.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-FF6446)](https://www.trychroma.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

A document-grounded conversational chatbot built on a Retrieval-Augmented Generation (RAG) pipeline. Users upload PDF, DOCX or HTML files, and the system answers questions using only the retrieved content of those files, with source references and follow-up question support.

The project is built to compare retrieval strategies, not just to wire a vector store to an LLM. It implements semantic search, BM25 keyword search, weighted Reciprocal Rank Fusion (RRF) and cross-encoder reranking, and ships an evaluation harness that measures both retrieval quality and answer quality.

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Key Features](#key-features)
3. [System Architecture](#system-architecture)
4. [Retrieval Pipeline](#retrieval-pipeline)
5. [Technology Stack](#technology-stack)
6. [Project Structure](#project-structure)
7. [Installation and Setup](#installation-and-setup)
8. [Running the Application](#running-the-application)
9. [API Endpoints](#api-endpoints)
10. [Evaluation Framework](#evaluation-framework)
11. [Configuration](#configuration)
12. [Known Limitations](#known-limitations)
13. [Future Improvements](#future-improvements)
14. [Author](#author)

## Problem Statement

A general-purpose LLM does not know the contents of a private document set, and when asked about it, it may produce plausible but unsupported answers. RAG addresses this by retrieving the relevant passages at question time and passing only those passages to the model as context.

Naive RAG has its own weaknesses: pure vector search can miss exact terms (names, identifiers, acronyms), and follow-up questions such as "what about its limitations?" are meaningless to a retriever without the earlier conversation. This project addresses both: keyword and semantic search are combined, results are reranked with a cross-encoder, and follow-up questions are rewritten into standalone queries before retrieval.

## Key Features

| Feature | Description | Implemented in |
|---|---|---|
| Document upload and processing | PDF, DOCX and HTML upload; 20 MB limit per file; SHA-256 duplicate detection; status tracking (`processing`, `completed`, `failed`) | `api/main.py`, `api/chroma_utils.py`, `api/db_utils.py` |
| Chunking and indexing | `RecursiveCharacterTextSplitter` (default 1000 characters, 200 overlap); batched embedding with exponential backoff on rate-limit and transient errors; deterministic chunk IDs so retried uploads do not create duplicates | `api/chroma_utils.py` |
| Semantic retrieval | Dense vector search in ChromaDB using `gemini-embedding-001`; `similarity`, `mmr` (default) and `similarity_score_threshold` modes | `api/langchain_utils.py` |
| BM25 keyword retrieval | `BM25Okapi` (rank-bm25) over the stored chunks, with regex tokenization | `api/langchain_utils.py` |
| Hybrid retrieval with RRF | Semantic and BM25 rankings merged with weighted Reciprocal Rank Fusion; weights and `k` configurable | `api/langchain_utils.py` |
| Cross-encoder reranking | Candidates rescored with `cross-encoder/ms-marco-MiniLM-L-6-v2`; falls back to the original order if reranking fails | `api/reranker.py` |
| Query rewriting | When a session has history, Gemini rewrites the latest question into a standalone question that is used for retrieval and reranking | `api/langchain_utils.py` |
| Conversational memory | Every exchange is stored in SQLite per session; the last 20 exchanges are supplied to the rewriter and to the answer prompt | `api/db_utils.py`, `api/main.py` |
| Source references | `/chat` returns the filename, page, chunk index and text of each chunk used as context | `api/langchain_utils.py`, `api/pydantic_models.py` |
| Metadata filtering | Optional ChromaDB `metadata_filter` on `/chat` (for example, restrict to one `file_id`) | `api/langchain_utils.py` |
| Evaluation framework | Retrieval metrics (Precision@K, Recall@K, MRR@K, Hit Rate@K) and LLM-judged answer metrics, with 30-question datasets | `evaluation/` |

## System Architecture

### Components

```mermaid
flowchart LR
    User([User])

    subgraph FE["Streamlit frontend (app/)"]
        SB["Sidebar: upload, list, delete"]
        CH["Chat interface"]
    end

    subgraph BE["FastAPI backend (api/)"]
        UP["POST /upload-doc"]
        DOCS["GET /list-docs, POST /delete-doc"]
        CHAT["POST /chat"]
        RAG["execute_rag() in langchain_utils.py"]
        RR["reranker.py"]
    end

    subgraph ST["Storage (local)"]
        CHROMA[("ChromaDB<br/>collection: rag_documents")]
        SQL[("SQLite rag_app.db<br/>chat_sessions, application_logs, document_store")]
    end

    subgraph EXT["Google Gemini API"]
        EMB["gemini-embedding-001"]
        LLM["gemini-2.5-flash"]
    end

    User --> FE
    SB --> UP
    SB --> DOCS
    CH --> CHAT
    UP --> EMB
    UP --> CHROMA
    UP --> SQL
    DOCS --> CHROMA
    DOCS --> SQL
    CHAT --> SQL
    CHAT --> RAG
    RAG --> CHROMA
    RAG --> RR
    RAG --> LLM
    RAG -. query embedding .-> EMB
```

### Document ingestion

```mermaid
flowchart TD
    A["Upload via POST /upload-doc"] --> B{"Extension is .pdf, .docx or .html?<br/>Size at most 20 MB? Not empty?"}
    B -- No --> X1["400 / 413 error"]
    B -- Yes --> C["Stream to temporary file and compute SHA-256"]
    C --> D{"Hash already in document_store?"}
    D -- Yes --> X2["409 Conflict"]
    D -- No --> E["Insert document record, status = processing"]
    E --> F["Load: PyPDFLoader, Docx2txtLoader or UnstructuredHTMLLoader"]
    F --> G["Split: RecursiveCharacterTextSplitter"]
    G --> H["Attach metadata: file_id, source, chunk_index (plus page for PDFs)"]
    H --> I["Embed in batches with gemini-embedding-001 and retry on rate limits"]
    I --> J[("Store in ChromaDB with IDs document_FILEID_chunk_N")]
    J --> K["Update status = completed and total_chunks"]
```

### Query flow

```mermaid
flowchart TD
    Q["POST /chat: question, session_id, strategy, top_k"] --> H["Load last 20 exchanges from SQLite"]
    H --> R{"History exists?"}
    R -- Yes --> RW["Gemini rewrites question into a standalone question"]
    R -- No --> S["Use the original question"]
    RW --> RET
    S --> RET

    subgraph RET["Retrieval by selected strategy"]
        direction LR
        P1["similarity"]
        P2["mmr (default)"]
        P3["similarity_score_threshold"]
        P4["hybrid: semantic + BM25 + RRF"]
    end

    RET --> RK{"RERANK_ENABLED?"}
    RK -- Yes --> CE["Cross-encoder rescoring of up to RERANKER_TOP_N candidates, keep top_k"]
    RK -- No --> CUT["Truncate to top_k"]
    CE --> CTX
    CUT --> CTX
    CTX["Stuff chunks into prompt with chat history and the original question"] --> GEN["gemini-2.5-flash generates answer"]
    GEN --> OUT["Return answer, sources, retrieved_chunks, session_id"]
    OUT --> LOG["Persist exchange to SQLite"]
```

## Retrieval Pipeline

The retrieval strategy is selected per request through the `retrieval_strategy` field of `/chat`. Reranking is a global switch controlled by `RERANK_ENABLED`.

| Strategy | Behavior |
|---|---|
| `similarity` | Plain top-k nearest-neighbour vector search in ChromaDB |
| `mmr` (default) | Maximal Marginal Relevance: fetches `FETCH_K` candidates and selects results balancing relevance and diversity (`LAMBDA_MULT`) |
| `similarity_score_threshold` | Vector search that discards results below `SIMILARITY_THRESHOLD` |
| `hybrid` | Semantic search and BM25 fused with weighted RRF |

### Semantic search

Chunks are embedded with `gemini-embedding-001` and stored in a persistent ChromaDB collection (`rag_documents`). At query time the (standalone) question is embedded with the same model and the nearest chunks are returned. Dense retrieval captures meaning, so it can match paraphrases, but it can be weak on exact tokens.

### BM25 keyword search

BM25 is a lexical ranking function based on term frequency, inverse document frequency and length normalization. In this project, `hybrid_search` reads the chunk texts out of ChromaDB (optionally restricted by the metadata filter), tokenizes them with a regex (`\b[a-zA-Z0-9_]+\b`, lowercased), builds a `BM25Okapi` index in memory, and scores the query against it. The index is rebuilt on every hybrid query; it is not persisted.

### Hybrid retrieval and Reciprocal Rank Fusion

Semantic and BM25 scores are on incompatible scales, so they are not added directly. RRF fuses the two ranked lists by rank position instead:

```
score(chunk) = HYBRID_SEMANTIC_WEIGHT / (RRF_K + semantic_rank)
             + HYBRID_BM25_WEIGHT     / (RRF_K + bm25_rank)
```

A chunk found by both retrievers accumulates both terms and rises in the ranking. Defaults are `RRF_K=60` and equal weights of `0.5`. Chunks are matched across the two lists by `(file_id, chunk_index, source, page)`. If BM25 cannot run (empty collection, no tokenizable text, or an empty query), the code falls back to semantic results only.

```mermaid
flowchart LR
    Q["Standalone question"] --> S["Semantic search<br/>top N"]
    Q --> B["BM25 over stored chunks<br/>top N"]
    S --> F["Weighted RRF<br/>1 / (k + rank)"]
    B --> F
    F --> L["Fused list<br/>N candidates"]
```

### Cross-encoder reranking

A bi-encoder (the embedding model) encodes the query and each chunk separately. A cross-encoder reads the query and a chunk together and outputs a relevance score, which is more accurate but too slow to run over the whole collection. The pipeline therefore uses it as a second stage: retrieve a wider candidate set, then rescore.

- Model: `cross-encoder/ms-marco-MiniLM-L-6-v2` (configurable via `RERANKER_MODEL`), loaded lazily on first use through `sentence-transformers`.
- When reranking is enabled, the retriever fetches `max(top_k, RERANKER_TOP_N)` candidates (20 by default), the cross-encoder scores each `(query, chunk)` pair, and the top `top_k` chunks are kept.
- The score is stored in the chunk metadata as `rerank_score` (it is not part of the API response).
- If reranking raises an exception, the error is logged and the original retrieval order is used.

### From retrieval to the LLM

1. The final chunks are passed to LangChain's `create_stuff_documents_chain`, which concatenates them into the `{context}` slot of the system prompt.
2. The prompt also receives the conversation history and the user's **original** question. The rewritten standalone question is used only for retrieval and reranking.
3. The system prompt instructs Gemini to answer from the retrieved context and to state when the information is not found in the uploaded documents. This is a prompt-level instruction, not a programmatic guarantee.
4. The API returns the answer together with the de-duplicated source chunks.

With the default API request (`top_k=4`) and reranking enabled, up to 20 candidates are retrieved and the 4 highest-scoring chunks reach the LLM.

## Technology Stack

| Technology | Purpose in this project |
|---|---|
| Python | Implementation language |
| LangChain (`langchain`, `langchain-core`, `langchain-community`, `langchain-classic`, `langchain-text-splitters`) | Prompt templates, document loaders, text splitting, stuff-documents chain, retriever abstraction |
| Google Gemini 2.5 Flash (`langchain-google-genai`) | Answer generation, query rewriting, and judge model for answer evaluation |
| Gemini Embeddings (`gemini-embedding-001`) | Chunk and query embeddings |
| ChromaDB (`chromadb`, `langchain-chroma`) | Persistent local vector store (`api/chroma_db/`) |
| rank-bm25 | `BM25Okapi` keyword scoring for hybrid retrieval |
| sentence-transformers | `CrossEncoder` runtime for reranking (see [Installation](#installation-and-setup)) |
| FastAPI and Uvicorn | REST API and ASGI server; interactive Swagger UI |
| Streamlit | Web UI for upload, document management and chat |
| SQLite (`sqlite3`) | Chat sessions, per-session message history, and document records |
| Pydantic | Request and response validation |
| pypdf, docx2txt, unstructured | PDF, DOCX and HTML text extraction |
| python-dotenv | Loads configuration from `.env` |
| requests | HTTP client for the Streamlit app and the answer-evaluation script |
| langsmith | Dependency for optional LangChain tracing (not referenced directly in project code) |

## Project Structure

```
Conventional-Rag-Chatbot/
├── api/                        # FastAPI backend
│   ├── main.py                 # App, endpoints, upload validation, logging
│   ├── langchain_utils.py      # Retrieval strategies, BM25, RRF, query rewriting, prompts, execute_rag()
│   ├── chroma_utils.py         # Loaders, chunking, Gemini embeddings with retry, ChromaDB indexing/deletion
│   ├── reranker.py             # Cross-encoder reranker (lazy-loaded, thread-safe)
│   ├── db_utils.py             # SQLite schema and helpers (sessions, history, documents)
│   └── pydantic_models.py      # Request/response schemas
├── app/                        # Streamlit frontend
│   ├── streamlit_app.py        # Entry point
│   ├── sidebar.py              # Upload, list and delete documents; model selector
│   ├── chat_interface.py       # Chat UI
│   └── api_utils.py            # HTTP client for the FastAPI backend (http://localhost:8000)
├── evaluation/                 # Evaluation harness
│   ├── evaluate_retrieval.py   # Precision@K, Recall@K, MRR@K, Hit Rate@K
│   ├── evaluate_answers.py     # LLM-judged answer metrics
│   ├── validate_labels.py      # Console view of labelled chunks vs. retrieved chunks
│   ├── validation_report.py    # Writes the same comparison to validation_report.txt
│   ├── dataset.json            # 30 retrieval questions with relevant chunk IDs
│   ├── answer_dataset.json     # 30 questions with reference answers
│   ├── results.json            # Output of a previous retrieval run
│   ├── answer_results.json     # Output of a previous answer-evaluation run
│   └── validation_report.txt   # Output of a previous validation run
├── documentation/              # Older API reference and user guide (see Known Limitations)
├── docs/                       # Five one-page sample PDFs for trying the app
├── repair_metadata.py          # One-off maintenance script, hard-coded to file_id 1
├── requirements.txt
├── .env.example
├── LICENSE
└── README.md
```

Created at runtime (not committed): `api/chroma_db/` (vector store), `api/rag_app.db` (SQLite), `api/app.log` (log file), and `api/uploads/` (temporary upload files, deleted after processing).

## Installation and Setup

### Prerequisites

- Python 3.11 or newer (`requirements.txt` only sets minimum versions, and the latest releases it resolves to require 3.11+)
- A Google Gemini API key
- Internet access on first run: the reranker model is downloaded from Hugging Face the first time reranking is used

### 1. Clone the repository

```bash
git clone https://github.com/Adityace05/Conventional-Rag-Chatbot.git
cd Conventional-Rag-Chatbot
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Windows (cmd)
.venv\Scripts\activate.bat

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install streamlit sentence-transformers
```

The second command is required because the code imports `streamlit` (frontend) and `sentence_transformers` (reranker), but neither is listed in `requirements.txt`. Installing `sentence-transformers` also installs PyTorch, which is a large download.

### 4. Get a Gemini API key

1. Open [Google AI Studio](https://aistudio.google.com/apikey) and sign in with a Google account.
2. Create an API key.
3. Copy it into your local `.env` file (next step). Never commit this file; it is already listed in `.gitignore`.

### 5. Configure environment variables

The committed `.env.example` still contains OpenAI-era placeholders and does not match the current code. Create a `.env` file in the repository root with the variables the code actually reads:

```env
# Required
GOOGLE_API_KEY=your_gemini_api_key_here

# Optional: LangSmith tracing via standard LangChain variables
# LANGCHAIN_TRACING_V2=true
# LANGCHAIN_API_KEY=your_langsmith_api_key_here
# LANGCHAIN_PROJECT=rag-chatbot
```

Every other setting has a default; see [Configuration](#configuration). The backend raises an error at import time if `GOOGLE_API_KEY` is missing.

## Running the Application

Run both commands from the repository root, in two separate terminals with the virtual environment activated. The backend uses package-relative imports, so it must be started as `api.main:app` from the root.

**Terminal 1: FastAPI backend**

```bash
uvicorn api.main:app --reload --port 8000
```

**Terminal 2: Streamlit frontend**

```bash
streamlit run app/streamlit_app.py
```

| Service | URL |
|---|---|
| Streamlit UI | http://localhost:8501 |
| FastAPI root / health | http://localhost:8000/ and http://localhost:8000/health |
| Swagger UI (interactive API docs) | http://localhost:8000/docs |
| ReDoc | http://localhost:8000/redoc |

The Streamlit client calls `http://localhost:8000` (hard-coded in `app/api_utils.py`), so the backend must run on port 8000 unless you edit that file. To try the app, upload one of the PDFs in `docs/` and ask a question about it. Because of the issue described under [Known Limitations](#known-limitations), the Swagger UI is currently the most reliable way to exercise the full pipeline, including strategy selection.

## API Endpoints

Base URL: `http://localhost:8000`. No authentication is implemented.

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Service status and API version |
| GET | `/health` | Health check |
| POST | `/chat` | Ask a question; runs the full RAG pipeline |
| POST | `/upload-doc` | Upload, validate, chunk, embed and index a document |
| GET | `/list-docs` | List uploaded documents |
| POST | `/delete-doc` | Remove a document from ChromaDB and SQLite |

### `POST /chat`

JSON body:

| Field | Type | Required | Default | Notes |
|---|---|---|---|---|
| `question` | string | yes | | 1 to 10,000 characters |
| `session_id` | string | no | new UUID | Omit to start a new session; reuse the returned value to continue it |
| `model` | enum | no | `gemini-2.5-flash` | `gemini-2.5-flash` is the only accepted value |
| `retrieval_strategy` | enum | no | `mmr` | `similarity`, `mmr`, `similarity_score_threshold`, `hybrid` |
| `top_k` | integer | no | `4` | 1 to 20 chunks passed to the LLM |
| `metadata_filter` | object | no | `null` | ChromaDB filter, for example `{"file_id": 1}` |

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
        "question": "How many vacation days do full-time employees get?",
        "retrieval_strategy": "hybrid",
        "top_k": 4,
        "metadata_filter": {"file_id": 1}
      }'
```

Response (shape; values are illustrative):

```json
{
  "answer": "...",
  "session_id": "3f0c9a52-....",
  "model": "gemini-2.5-flash",
  "sources": [
    {
      "filename": "RAG_Document_2.pdf",
      "page": 1,
      "chunk_index": 0,
      "content": "..."
    }
  ],
  "retrieved_chunks": 1
}
```

Errors: `422` for schema violations, `500` with a `detail` message if retrieval or generation fails.

### `POST /upload-doc`

Multipart form upload with a single `file` field.

```bash
curl -X POST http://localhost:8000/upload-doc \
  -F "file=@docs/RAG_Document_2.pdf"
```

```json
{
  "message": "Document uploaded and indexed successfully.",
  "file_id": 1,
  "filename": "RAG_Document_2.pdf",
  "status": "completed",
  "total_chunks": 1
}
```

| Status | Cause |
|---|---|
| 400 | Missing or invalid filename, unsupported extension, or empty file |
| 409 | A file with the same SHA-256 hash was already uploaded |
| 413 | File exceeds 20 MB |
| 500 | Indexing failed (the document is marked `failed`) |

Uploads are embedded in batches with a delay between batches (`EMBEDDING_BATCH_SIZE`, `EMBEDDING_BATCH_DELAY`) to stay within Gemini rate limits, so large files take a while and the request stays open until indexing completes.

### `GET /list-docs`

```bash
curl http://localhost:8000/list-docs
```

Returns a list of objects with `id`, `filename`, `upload_timestamp`, `status`, `total_chunks` and `file_size`, newest first.

### `POST /delete-doc`

```bash
curl -X POST http://localhost:8000/delete-doc \
  -H "Content-Type: application/json" \
  -d '{"file_id": 1}'
```

```json
{ "message": "Document deleted successfully.", "file_id": 1 }
```

Returns `404` if no chunks exist for that `file_id`. `file_id` must be greater than 0. Note that this endpoint deletes the vector chunks first and the SQLite record second.

## Evaluation Framework

All evaluation scripts live in `evaluation/`. The commands below assume you run them from the repository root. The retrieval and validation scripts import the project's ChromaDB store (so `GOOGLE_API_KEY` must be set), and all of them expect the evaluated document to already be uploaded.

### Retrieval evaluation

`evaluation/evaluate_retrieval.py` compares three strategies, `similarity`, `hybrid` and `hybrid_rerank` (hybrid followed by the cross-encoder), at K = 1, 3 and 5, over 20 retrieved candidates per question. Metrics are computed on `chunk_index` values and averaged across questions:

| Metric | Definition |
|---|---|
| Precision@K | Relevant chunks in the top K divided by K |
| Recall@K | Distinct relevant chunks in the top K divided by the total number of relevant chunks |
| MRR@K | Reciprocal rank of the first relevant chunk within the top K (0 if none) |
| Hit Rate@K | 1 if at least one relevant chunk appears in the top K, otherwise 0 |

```bash
python evaluation/evaluate_retrieval.py
```

Prints a comparison table and writes `evaluation/results.json`.

### Answer evaluation

`evaluation/evaluate_answers.py` sends each question to the running `/chat` endpoint (`hybrid` strategy, `top_k=4`, filtered to `file_id=1`), then asks Gemini 2.5 Flash to act as a judge. The judge sees the question, the reference answer, the generated answer and the retrieved context, and scores each metric from 1 to 5:

| Metric | What it checks |
|---|---|
| Faithfulness | Whether the claims in the answer are supported by the retrieved context |
| Answer relevancy | Whether the answer addresses the question |
| Context precision | How much of the retrieved context is relevant |
| Context recall | Whether the retrieved context contains the information in the reference answer |
| Answer correctness | How closely the answer matches the reference answer |

```bash
# Terminal 1: backend must be running
uvicorn api.main:app --port 8000

# Terminal 2
python evaluation/evaluate_answers.py
```

Progress is saved after every question to `evaluation/answer_results.json`, and averages are printed at the end.

### Label validation helpers

```bash
python evaluation/validate_labels.py       # prints labelled vs. retrieved chunks to the console
python evaluation/validation_report.py     # writes evaluation/validation_report.txt
```

### Notes on interpreting results

- The two datasets (30 questions each) were authored against a specific research-proposal PDF indexed as `file_id=1`. That PDF is **not** included in this repository, so the committed datasets cannot be reproduced as-is. To evaluate your own document, upload it, then update `file_id` and the `relevant_chunk_ids` labels in `dataset.json` and `answer_dataset.json` (`validate_labels.py` helps with labelling).
- `evaluate_retrieval.py` contains its own copy of the hybrid logic. It differs slightly from the API: it tokenizes on whitespace and drops BM25 hits with a score of zero.
- Answer metrics are LLM-as-judge scores, and the judge is the same model family as the generator, so they are a useful relative signal rather than an independent benchmark.
- `results.json`, `answer_results.json` and `validation_report.txt` are outputs of earlier local runs. This README does not quote them; run the scripts on your own data to obtain current numbers.

## Configuration

All settings are read from environment variables (via `.env`) and have defaults, except `GOOGLE_API_KEY`.

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_API_KEY` | none (required) | Gemini API key for generation, embeddings and the evaluation judge |
| `LLM_MODEL` | `gemini-2.5-flash` | Default generation model; names not starting with `gemini-` fall back to this value |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model used at index and query time |
| `RETRIEVAL_STRATEGY` | `mmr` | Default strategy when none is passed (the API always passes one, defaulting to `mmr`) |
| `TOP_K` | `8` | Default number of chunks when `top_k` is not passed; `/chat` always passes `top_k` (default 4) |
| `FETCH_K` | `20` | Candidate pool size for MMR |
| `LAMBDA_MULT` | `0.5` | MMR relevance/diversity trade-off (0 to 1) |
| `SIMILARITY_THRESHOLD` | `0.5` | Minimum score for `similarity_score_threshold` (0 to 1) |
| `HYBRID_SEMANTIC_WEIGHT` | `0.5` | RRF weight of the semantic ranking |
| `HYBRID_BM25_WEIGHT` | `0.5` | RRF weight of the BM25 ranking |
| `RRF_K` | `60` | RRF rank-smoothing constant |
| `RERANK_ENABLED` | `true` | Enable cross-encoder reranking |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder checkpoint |
| `RERANKER_TOP_N` | `20` | Candidates retrieved and scored when reranking is on |
| `RERANKER_TOP_K` | `5` | Fallback result count inside the reranker; the pipeline passes its own `top_k`, so this rarely applies |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks; must be smaller than `CHUNK_SIZE` |
| `EMBEDDING_BATCH_SIZE` | `10` | Chunks embedded per batch during upload |
| `EMBEDDING_BATCH_DELAY` | `2` | Seconds to wait between embedding batches |
| `EMBEDDING_MAX_RETRIES` | `5` | Maximum attempts for a failing embedding call |
| `EMBEDDING_RETRY_DELAY` | `2` | Base delay in seconds for exponential backoff (server-suggested retry delays are honored when larger) |

Invalid values (non-positive sizes, weights below zero, an unknown strategy, and so on) raise an error at startup. Chunking settings apply at indexing time, so changing them requires re-uploading documents.

## Known Limitations

This section describes the current state of the repository so the rest of the README can be taken at face value.

- **Streamlit model selector is out of sync with the API.** `app/sidebar.py` still offers `gpt-4o` and `gpt-4o-mini`, but the API only accepts `gemini-2.5-flash`, so chat requests sent from the Streamlit UI are rejected with a 422 validation error until the options are updated. Document upload, listing and deletion from the UI are unaffected.
- **The UI exposes less than the API.** It does not send `retrieval_strategy`, `top_k` or `metadata_filter` (the API defaults of `mmr` and 4 apply), and it does not display the `sources` returned by `/chat`.
- **Dependency and template drift.** `requirements.txt` omits `streamlit` and `sentence-transformers`, and `.env.example` and the files in `documentation/` still describe an earlier OpenAI-based version (for example, a `message` request field that the current `/chat` does not accept). This README reflects the code.
- **BM25 is rebuilt per query** from all stored chunks, which is simple but will not scale to large collections.
- **Local, single-user scope.** There is no authentication, CORS allows all origins, and the Streamlit client targets a hard-coded localhost URL. There are no automated unit tests in the repository.

## Future Improvements

These are planned improvements, not existing features.

- Update the Streamlit sidebar to match the API model list, add controls for retrieval strategy and `top_k`, and render the returned source references.
- Add `streamlit` and `sentence-transformers` to `requirements.txt` and refresh `.env.example` and `documentation/`.
- Persist the BM25 index (or move to a store with native hybrid search) instead of rebuilding it for every hybrid query.
- Make the API base URL configurable for the frontend through an environment variable.
- Stream generated tokens to the UI.
- Add authentication, a restricted CORS policy and rate limiting before any multi-user deployment.
- Add unit and integration tests, and CI that runs them.
- Ship a small sample evaluation set that matches the PDFs in `docs/`, so the evaluation scripts are reproducible from a fresh clone.
- Evaluate query rewriting on multi-turn questions, and consider an independent judge model for answer evaluation.

## Author

**Aditya Santosh Khade**
GitHub: [https://github.com/Adityace05](https://github.com/Adityace05)

Released under the [MIT License](./LICENSE).
