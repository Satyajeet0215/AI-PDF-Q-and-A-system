# AI PDF QnA Chatbot (RAG)

A **Retrieval-Augmented Generation (RAG)** web application that lets users upload a PDF and ask questions in natural language. Answers are generated **only from the uploaded document** — not from the LLM's general knowledge.

Built with **Python**, **LangChain**, **ChromaDB**, **HuggingFace Embeddings**, **Groq API**, and **Streamlit**.

---

## Problem Statement

Reading long PDFs (policies, reports, research papers, manuals) is time-consuming. Users want to ask questions like *"How many leave days are allowed?"* and get accurate answers grounded in the document.

Generic chatbots often:
- Cannot process full PDFs reliably
- Answer from pretrained knowledge instead of the document
- **Hallucinate** (make up facts)

This project uses **strict RAG** to retrieve relevant sections first, then generate context-only answers with multiple anti-hallucination safeguards.

---

## Features

- **PDF upload** — Process any PDF and chat with its content
- **Strict RAG pipeline** — Retrieve → filter → generate (not a generic ChatGPT wrapper)
- **Relevance filtering** — Discards low-similarity chunks before the LLM sees them
- **Anti-hallucination controls** — Strict prompt, temperature 0, and grounding check
- **Explicit rejection** — Returns a fixed message when the answer is not in the PDF
- **Chat history** — Multi-turn conversation during a session
- **Retrieval debug mode** — Inspect retrieved chunks and similarity scores
- **Session caching** — PDF is embedded once; follow-up questions are fast

---

## Architecture

```
User (Browser)
      │
      ▼
┌─────────────────┐
│    app.py       │  Streamlit UI — upload, chat, debug toggle
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  rag_engine.py  │  Core RAG logic
└────────┬────────┘
         │
         ├── INGEST (once per PDF)
         │   PyPDFLoader → Chunking → Embeddings → ChromaDB
         │
         └── QUERY (each question)
             Retrieve top-k → Relevance filter → Groq LLM → Grounding → Answer
```

### End-to-end workflow

```
PDF Upload
    → Text Extraction (PyPDFLoader)
    → Chunking (500 chars, 80 overlap)
    → Embeddings (HuggingFace MiniLM-L6-v2)
    → Vector Store (ChromaDB, cosine similarity)
    → Retrieval (top-5 similar chunks)
    → Relevance Filter (score ≥ 0.48)
    → LLM (Groq Llama 3.1, temperature 0)
    → Grounding Check
    → Final Answer
```

### Three anti-hallucination gates

| Gate | What it does |
|------|--------------|
| **1. Relevance filter** | Drops chunks with similarity score below `0.48` |
| **2. Strict system prompt** | Instructs LLM to use only provided context |
| **3. Grounding check** | Verifies answer terms appear in retrieved context |

If no relevant context is found, the app responds:

> *"I could not find this information in the uploaded document."*

---

## Tech Stack

| Technology | Purpose |
|------------|---------|
| **Python 3.10+** | Core language |
| **Streamlit** | Web UI |
| **LangChain** | Orchestrates PDF loading, chunking, retrieval, and LLM |
| **ChromaDB** | Vector database for similarity search |
| **HuggingFace (`all-MiniLM-L6-v2`)** | Local embedding model (free, no API key) |
| **Groq API (`llama-3.1-8b-instant`)** | Fast LLM inference for answer generation |
| **PyPDF** | PDF text extraction |

---

## Project Structure

```
AI PDF chatbot/
├── app.py                 # Streamlit UI (upload, chat, debug)
├── rag_engine.py          # RAG pipeline (chunk, embed, retrieve, generate)
├── test_rag_cases.py      # Automated test suite (10 scenarios)
├── requirements.txt       # Python dependencies
├── docs/
│   └── RAG_ARCHITECTURE.md   # Detailed architecture & design notes
└── README.md              # This file
```

---

## Prerequisites

- **Python 3.10+** (3.11 or 3.12 recommended)
- **Groq API key** — Get one free at [console.groq.com](https://console.groq.com)
- **Internet** (first run only) — To download the HuggingFace embedding model (~90 MB). After that, it runs from local cache.

---

## Installation

### 1. Clone or download the project

```bash
cd "/path/to/AI PDF chatbot"
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Important:** Always use the virtual environment. Running Streamlit with system Python causes `ModuleNotFoundError: No module named 'langchain_community'`.

---

## How to Run

```bash
source venv/bin/activate
streamlit run app.py
```

Open the URL shown in the terminal (usually **http://localhost:8501**).

### Usage

1. Enter your **Groq API key**
2. **Upload a PDF**
3. Wait for *"PDF processed successfully!"*
4. Ask questions in the chat input
5. Optional: enable **"Show retrieval debug info"** to see chunks and scores

---

## Configuration

All RAG settings are in `rag_engine.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `CHUNK_SIZE` | `500` | Characters per text chunk |
| `CHUNK_OVERLAP` | `80` | Overlap between consecutive chunks |
| `TOP_K` | `5` | Number of chunks retrieved per question |
| `MIN_RELEVANCE_SCORE` | `0.48` | Minimum similarity to pass to LLM |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | HuggingFace embedding model |
| `LLM_MODEL` | `llama-3.1-8b-instant` | Groq LLM model |
| LLM temperature | `0` | Deterministic, low-hallucination output |

---

## Running Tests

The test suite uses a sample document with 5 in-document and 5 out-of-document questions.

```bash
source venv/bin/activate

# Retrieval-only (no API key needed)
python test_rag_cases.py

# Full pipeline including LLM answers
GROQ_API_KEY=your_key_here python test_rag_cases.py
```

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'langchain_community'`

You are not using the project virtual environment.

```bash
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Or run directly:

```bash
./venv/bin/streamlit run app.py
```

### `httpx.ProxyError: 403 Forbidden` (HuggingFace download)

The embedding model download is blocked by a system proxy. The app tries to load from **local cache first**.

**Fix:**
1. Run once with working internet (outside proxy if possible) to cache the model
2. Retry — subsequent runs use `local_files_only=True`

### Answers seem wrong or hallucinated

1. Enable **retrieval debug mode** and check similarity scores
2. If scores are low (< 0.48), the question may not be answerable from the PDF
3. Try a PDF with clear text (scanned/image PDFs may extract poorly)

### PDF processing is slow the first time

The HuggingFace embedding model loads on first use (~5–10 seconds). After that, it is cached in memory and on disk.

---

## How It Works (Brief)

1. **Upload** — PDF bytes are saved temporarily and parsed page by page.
2. **Chunk** — Text is split into overlapping 500-character segments.
3. **Embed** — Each chunk is converted to a 384-dimensional vector (meaning representation).
4. **Store** — Vectors are saved in ChromaDB with cosine similarity indexing.
5. **Question** — User query is embedded and compared against all stored chunks.
6. **Retrieve** — Top 5 most similar chunks are fetched; those below 0.48 relevance are dropped.
7. **Generate** — Filtered chunks + question are sent to Groq Llama with a strict system prompt.
8. **Ground** — Answer is checked against context; unsupported answers are rejected.

For deeper design notes, see [`docs/RAG_ARCHITECTURE.md`](docs/RAG_ARCHITECTURE.md).

---

## Future Improvements

- [ ] Source page citations in every answer
- [ ] Multi-PDF support
- [ ] Persistent chat history across sessions
- [ ] Cloud deployment (Streamlit Cloud / Docker)
- [ ] Reranking retrieved chunks for better precision
- [ ] Support for scanned PDFs (OCR)

---

## License

This project is for educational and portfolio purposes.
