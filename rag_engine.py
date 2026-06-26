"""Strict RAG engine: retrieval, relevance filtering, and context-only answering."""

from __future__ import annotations

from dataclasses import dataclass, field

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

import os
import re
import tempfile

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "has", "have", "been", "will", "would", "could", "should", "about", "into",
    "their", "there", "they", "them", "than", "then", "also", "each", "per",
    "not", "any", "all", "can", "may", "who", "what", "when", "where", "which",
    "how", "does", "did", "its", "our", "your", "his", "her", "she", "him",
}

# Retrieval settings
TOP_K = 5
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama-3.1-8b-instant"

# Relevance threshold on a 0–1 scale (higher = more similar).
# Chroma cosine distance = 1 - cosine_similarity (range ~0–2 for unit vectors).
# We map via chroma_cosine_relevance() below.
# 0.48 passes paraphrased in-document queries (~0.50–0.75) while rejecting
# unrelated ones that typically score below ~0.42 with MiniLM-L6-v2.
MIN_RELEVANCE_SCORE = 0.48

REJECTION_MESSAGE = "I could not find this information in the uploaded document."

SYSTEM_PROMPT = """You are a strict document Q&A assistant.

Rules you MUST follow:
1. Answer ONLY using the context provided below. Do not use outside or general knowledge.
2. Do not guess, assume, or fabricate any information — even if you know the answer from training.
3. Before answering, verify the specific fact requested is explicitly stated in the context.
4. If the context does not contain enough information to answer the question, respond EXACTLY with:
   "I could not find this information in the uploaded document."
5. Keep answers concise and cite only facts present in the context.
6. Mentioning a company name or topic in the context is NOT enough — the specific answer must be present.

Context:
{context}"""

HUMAN_PROMPT = "Question: {question}"


@dataclass
class RetrievedChunk:
    content: str
    page: int | None
    relevance_score: float


@dataclass
class RAGResponse:
    answer: str
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    rejected: bool = False
    context_used: str = ""


def chroma_cosine_relevance(distance: float) -> float:
    """Map Chroma cosine distance to a clamped 0–1 relevance score."""
    return max(0.0, min(1.0, 1.0 - distance))


_embeddings_instance: HuggingFaceEmbeddings | None = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Load embeddings model once and reuse across requests.

    Uses local HuggingFace cache first to avoid proxy/network errors
    (e.g. httpx.ProxyError: 403 when HTTP_PROXY is set).
    """
    global _embeddings_instance
    if _embeddings_instance is not None:
        return _embeddings_instance

    try:
        _embeddings_instance = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"local_files_only": True},
        )
        return _embeddings_instance
    except (OSError, ValueError):
        pass

    # Fallback: download model with system proxy variables temporarily disabled
    proxy_vars = (
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
        "http_proxy", "https_proxy", "all_proxy",
    )
    saved = {k: os.environ.pop(k) for k in proxy_vars if k in os.environ}
    try:
        _embeddings_instance = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        return _embeddings_instance
    finally:
        os.environ.update(saved)


def build_vectorstore(documents: list[Document]) -> Chroma:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\nSection", "\n\n", "\n", ". ", " ", ""],
    )
    docs = text_splitter.split_documents(documents)

    return Chroma.from_documents(
        docs,
        get_embeddings(),
        collection_metadata={"hnsw:space": "cosine"},
        relevance_score_fn=chroma_cosine_relevance,
    )


def process_pdf_file(pdf_path: str) -> Chroma:
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    return build_vectorstore(documents)


def process_pdf_upload(file_bytes: bytes) -> Chroma:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file_bytes)
        pdf_path = tmp_file.name

    try:
        return process_pdf_file(pdf_path)
    finally:
        os.remove(pdf_path)


def build_vectorstore_from_text(
    text: str, metadata: dict | None = None
) -> Chroma:
    """Build a vector store from plain text (used by tests)."""
    doc = Document(page_content=text, metadata=metadata or {"page": 0})
    return build_vectorstore([doc])


def retrieve_relevant_chunks(
    vectorstore: Chroma, query: str, top_k: int = TOP_K
) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
    """
    Retrieve chunks with relevance scores.
    Returns (filtered_chunks, all_retrieved_chunks).
    """
    raw_results = vectorstore.similarity_search_with_score(query, k=top_k)
    results = [(doc, chroma_cosine_relevance(score)) for doc, score in raw_results]

    all_chunks = [
        RetrievedChunk(
            content=doc.page_content,
            page=doc.metadata.get("page"),
            relevance_score=round(score, 4),
        )
        for doc, score in results
    ]

    filtered = [c for c in all_chunks if c.relevance_score >= MIN_RELEVANCE_SCORE]
    return filtered, all_chunks


def ground_answer(answer: str, context: str) -> str:
    """
    Reject answers whose substantive terms are not supported by the context.
    Catches hallucinations when retrieval returns loosely related chunks.
    """
    if REJECTION_MESSAGE in answer:
        return answer

    context_lower = context.lower()
    tokens = re.findall(r"[a-z0-9$]+", answer.lower())
    substantive = [t for t in tokens if t not in STOPWORDS and len(t) > 2]

    if not substantive:
        return answer

    supported = sum(1 for t in substantive if t in context_lower)
    overlap_ratio = supported / len(substantive)

    if overlap_ratio < 0.5:
        return REJECTION_MESSAGE

    return answer


def format_context(chunks: list[RetrievedChunk]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        page_label = f"page {chunk.page + 1}" if chunk.page is not None else "unknown page"
        parts.append(
            f"[Source {i} | {page_label} | relevance={chunk.relevance_score}]\n"
            f"{chunk.content}"
        )
    return "\n\n---\n\n".join(parts)


def generate_answer(
    query: str,
    vectorstore: Chroma,
    groq_api_key: str,
    *,
    top_k: int = TOP_K,
    min_relevance: float = MIN_RELEVANCE_SCORE,
) -> RAGResponse:
    filtered_chunks, all_chunks = retrieve_relevant_chunks(vectorstore, query, top_k)

    if not filtered_chunks:
        return RAGResponse(
            answer=REJECTION_MESSAGE,
            retrieved_chunks=all_chunks,
            rejected=True,
        )

    context = format_context(filtered_chunks)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", HUMAN_PROMPT),
        ]
    )

    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name=LLM_MODEL,
        temperature=0,
    )

    chain = prompt | llm
    result = chain.invoke({"context": context, "question": query})
    answer = result.content.strip()

    if not answer:
        answer = REJECTION_MESSAGE
    else:
        answer = ground_answer(answer, context)

    return RAGResponse(
        answer=answer,
        retrieved_chunks=all_chunks,
        rejected=False,
        context_used=context,
    )


def relevance_from_distance(distance: float) -> float:
    """Convert Chroma cosine distance to 0–1 relevance (for documentation/tests)."""
    return chroma_cosine_relevance(distance)
