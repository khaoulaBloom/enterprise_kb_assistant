# Enterprise Knowledge Base Assistant

A multi-user RAG web app built with Streamlit.  
Users can upload sources (PDF, TXT, URL), ask questions, and get grounded answers with citations.

## Why this project 

This project demonstrates end-to-end product engineering:

- Full UI implementation (auth screens + app shell + chat/dashboard/analytics pages)
- Retrieval-augmented generation (RAG) pipeline integration
- User authentication and session persistence
- Per-user data isolation (no cross-user leaks)
- Local-first deployment with Ollama + ChromaDB
- Continuous UI refinement for production-style polish

## What I implemented

### Product and UX
- Custom **Sign up** and **Log in** pages
- Multi-page interface:
  - Dashboard
  - Chat
  - Sources
  - Upload
  - Analytics
  - Settings
- Light/Dark mode support across the app
- Chat UI improvements:
  - Better spacing, alignment, and message readability
  - Improved action/tip cards on the right panel
  - Cleaner feedback buttons and message chip styling

### Core functionality
- Ingestion of:
  - PDF files
  - TXT files
  - Web URLs
- Chunking + embeddings + vector indexing
- Retrieval pipeline with:
  - Semantic search
  - Optional hybrid search
  - Optional query rewriting
  - Optional reranking
- Answer generation via local Ollama model
- Source-aware citation display

### Data and security behavior
- User signup/signin with hashed+salted passwords
- Session token handling with expiration and remember-me flow
- Per-user storage separation:
  - chat history
  - analytics logs
  - source/index registry
  - vector database directory
- New users start with clean workspace (no other users’ data)

## Tech stack

- **Frontend/App**: Streamlit
- **Embeddings**: SentenceTransformers (`all-MiniLM-L6-v2`)
- **Vector DB**: ChromaDB (persistent local)
- **Reranker**: CrossEncoder (`ms-marco-MiniLM-L-6-v2`)
- **LLM**: Ollama (`llama3.1`)
- **Document parsing**: PyMuPDF, pypdf
- **URL parsing**: requests, BeautifulSoup

## Architecture (high level)

1. User uploads source(s)
2. App extracts text and chunks it
3. Chunks are embedded and stored in ChromaDB
4. User asks a question
5. Retriever fetches relevant chunks
6. Optional rewrite + rerank improves retrieval quality
7. Ollama generates answer from retrieved context
8. App stores chat + analytics in user-scoped files

## Project structure

```text
.
├── app.py
├── requirements.txt
├── src/
│   ├── pipeline.py
│   ├── ingestion.py
│   ├── retriever.py
│   ├── reranker.py
│   ├── query_rewriter.py
│   ├── llm.py
│   ├── vector_store.py
│   ├── embeddings.py
│   ├── chunker.py
│   ├── pdf_loader.py
│   ├── text_loader.py
│   └── web_loader.py
├── data/
│   ├── uploads/
│   └── user_data/
└── chroma_db_users/
```

## Run locally

### 1) Create environment and install deps

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Start Ollama

```bash
ollama pull llama3.1
ollama serve
```

### 3) Run the app

```bash
python3 -m streamlit run app.py
```

## Environment variables

- `APP_AUTH_SECRET`  
  Secret used to sign auth session tokens.

- `APP_STORAGE_LIMIT_GB`  
  UI storage limit display (default: `5`).

## Notes for reviewers

- This project is designed for local/development use.
- Runtime user data and local vector DB files are git-ignored.
- The focus is on practical product engineering: UX + backend integration + state/auth correctness.
