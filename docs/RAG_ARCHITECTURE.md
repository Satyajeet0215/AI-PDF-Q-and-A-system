# RAG Architecture & Hallucination Fix

## 1. Current Architecture

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐
│ PDF Upload  │───▶│ PyPDFLoader  │───▶│  Chunking   │───▶│  Embeddings  │
│ (Streamlit) │    │ (text extract)│    │ 500/80 chars│    │ MiniLM-L6-v2 │
└─────────────┘    └──────────────┘    └─────────────┘    └──────┬───────┘
                                                                    │
┌─────────────┐    ┌──────────────┐    ┌─────────────┐             ▼
│   Answer    │◀───│  Groq LLM    │◀───│   Prompt    │    ┌──────────────┐
│  (user UI)  │    │  temp=0      │    │ strict RAG  │◀───│   ChromaDB   │
└─────────────┘    └──────────────┘    └─────────────┘    │ cosine index │
       ▲                                    ▲              └──────▲───────┘
       │                                    │                     │
       │              ┌─────────────────────┴──────────┐          │
       └──────────────│  Grounding check (post-LLM)    │          │
                      └────────────────────────────────┘          │
                                                                    │
                      ┌─────────────────────────────────────────────┘
                      │  User question → top-5 similarity search
                      │  → filter by relevance ≥ 0.48
                      └─────────────────────────────────────────────
```

### File structure

| File | Role |
|------|------|
| `app.py` | Streamlit UI, session state, chat history |
| `rag_engine.py` | Core RAG: chunking, retrieval, prompting, grounding |
| `test_rag_cases.py` | 10 test cases (5 in-doc, 5 out-of-doc) |
| `docs/RAG_ARCHITECTURE.md` | This document |

---

## 2. Complete Flow (Step by Step)

### Step 1 — PDF Upload
User uploads a PDF via Streamlit `file_uploader`. Bytes are written to a temp file.

### Step 2 — Text Extraction
`PyPDFLoader` reads each page and produces `Document` objects with `page_content` and `metadata.page`.

### Step 3 — Chunking
`RecursiveCharacterTextSplitter` splits text into **500-character chunks** with **80-char overlap**, preferring splits at `\nSection` boundaries so handbook sections stay coherent.

### Step 4 — Embedding Generation
`HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`) converts each chunk into a 384-dim vector.

### Step 5 — Vector Database Storage
`Chroma.from_documents()` stores vectors with **cosine distance** (`hnsw:space: cosine`).

### Step 6 — Retrieval
On each question, `similarity_search_with_score(query, k=5)` returns the 5 nearest chunks.

### Step 7 — Relevance Filtering (Gate 1)
Each distance is converted to relevance: `relevance = max(0, 1 - distance)`.

Chunks with **relevance < 0.48** are discarded. If none remain → rejection message.

### Step 8 — Prompt Creation
A strict system prompt injects only the filtered chunks as context. `temperature=0` for deterministic output.

### Step 9 — LLM Response (Gate 2)
Groq `llama-3.1-8b-instant` generates an answer using **only** the provided context.

### Step 10 — Grounding Check (Gate 3)
`ground_answer()` verifies ≥50% of substantive answer tokens appear in the context. If not → rejection message.

---

## 3. Root Cause of Hallucinations (Original Code)

| Issue | Why it caused hallucinations |
|-------|------------------------------|
| **Weak default prompt** | LangChain `load_qa_chain` uses a soft instruction: *"If you don't know, say you don't know"* — LLMs routinely ignore this. |
| **No relevance threshold** | `similarity_search()` always returned 4 chunks, even if completely unrelated (e.g. "capital of France" still got handbook chunks). |
| **No score filtering** | Irrelevant chunks were passed to the LLM, which filled gaps with pretrained knowledge. |
| **`temperature` not set** | Default LLM creativity increased fabrication risk. |
| **Oversized chunks (1000 chars)** | Entire document sections merged into one chunk, lowering retrieval precision. |
| **No grounding check** | No post-hoc verification that the answer text actually appears in context. |
| **Re-processing on every rerun** | (Fixed earlier) caused inconsistent state; unrelated to hallucinations but hurt reliability. |

**Primary root cause:** The LLM received loosely related or insufficient context **without** being strictly constrained, so it defaulted to parametric (pretrained) knowledge.

---

## 4. Changes Made

### 4.1 Extracted `rag_engine.py`
Separates RAG logic from UI — easier to test and explain in interviews.

### 4.2 Strict system prompt
Explicit rules: use only context, verify fact is present, exact rejection message, no training-data knowledge.

### 4.3 Relevance threshold = **0.48**

**Why 0.48?**

- Chroma cosine distance maps to relevance via `1 - distance`.
- With `all-MiniLM-L6-v2`, in-document paraphrased questions score **~0.50–0.75**.
- Unrelated questions (e.g. "capital of France") score **< 0.05**.
- Borderline entity-overlap queries (e.g. "CEO of Acme Corp") score **~0.50** — retrieval passes, but Gates 2 & 3 reject.
- Threshold **0.48** balances recall for valid questions vs. precision for off-topic ones.

### 4.4 Improved chunking
- Size: 1000 → **500** chars
- Overlap: 100 → **80**
- Separators prioritize `\nSection` boundaries
- top_k: 4 → **5**

### 4.5 Custom cosine relevance function
LangChain's default euclidean mapping is wrong for cosine space. We use `chroma_cosine_relevance()`.

### 4.6 `temperature=0`
Eliminates random creative outputs.

### 4.7 Grounding check
Rejects answers where <50% of substantive tokens appear in retrieved context.

### 4.8 Debug mode in UI
Checkbox to show retrieved chunks and scores per answer.

---

## 5. Updated RAG Workflow

```
Question
   │
   ▼
Embed query ──▶ Chroma top-5 search
   │
   ▼
Filter chunks (relevance ≥ 0.48)
   │
   ├── No chunks pass ──▶ "I could not find this information..."
   │
   ▼
Build context string with source labels
   │
   ▼
LLM (strict prompt, temp=0)
   │
   ▼
Grounding check (token overlap ≥ 50%)
   │
   ├── Fails ──▶ rejection message
   │
   ▼
Return answer to user
```

---

## 6. Test Cases (10)

Run: `python test_rag_cases.py` (retrieval only) or `GROQ_API_KEY=... python test_rag_cases.py` (full pipeline).

Sample document: Acme Corp Employee Handbook (fictional).

### In-document questions (should answer)

| # | Question | Best score | Retrieved chunk | Expected answer |
|---|----------|------------|-----------------|-----------------|
| 1 | When was Acme Corp founded? | ~0.61 | Section 1: Company Overview | 2010 |
| 2 | How many days of paid annual leave? | ~0.67 | Section 3: Leave Policy | 20 days |
| 3 | What are the standard working hours? | ~0.50 | Section 1–2 (hours section) | 9:00 AM to 6:00 PM |
| 4 | How many weeks of parental leave? | ~0.64 | Section 3: Leave Policy | 16 weeks |
| 5 | Minimum software engineer salary? | ~0.49 | Section 3–4 (compensation) | $95,000 |

### Out-of-document questions (should reject)

| # | Question | Best score | Retrieved chunk | Expected answer |
|---|----------|------------|-----------------|-----------------|
| 6 | Who is the CEO of Acme Corp? | ~0.50 | Section 1 (loose match) | Rejection (no CEO in doc) |
| 7 | Stock price of Acme Corp? | ~0.44 | Below threshold | Rejection |
| 8 | How many offices does Google have? | ~0.23 | Below threshold | Rejection |
| 9 | Capital of France? | ~0.02 | Below threshold | Rejection |
| 10 | Free lunch for employees? | ~0.56 | Section 1 (loose match) | Rejection (not in doc) |

**Note on tests 6 & 10:** Retrieval may pass (entity "Acme Corp" appears in context), but the **LLM prompt + grounding check** ensure the final answer is the rejection message because the specific fact is absent.

---

## 7. Interview Talking Points

1. **What is RAG?** Retrieve relevant docs → augment prompt → generate answer.
2. **Why hallucinate?** LLM parametric knowledge fills gaps when context is missing or weak.
3. **Three-gate design:** Relevance threshold → strict prompt → grounding check.
4. **Why cosine + MiniLM?** Fast, local, free embeddings; cosine suits normalized sentence vectors.
5. **Why chunk size matters?** Too large = noisy retrieval; too small = lost context.
6. **Trade-off:** Lower threshold = more recall but more false positives; mitigated by Gates 2 & 3.

---

## 8. How to Run

```bash
cd "/Users/satya/Desktop/AI PDF chatbot"
source venv/bin/activate
streamlit run app.py

# Tests (retrieval only)
python test_rag_cases.py

# Tests (full pipeline)
GROQ_API_KEY=your_key python test_rag_cases.py
```
