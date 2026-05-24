"""
Cash AI - RAG Q&A Service with Guardrails
FastAPI application that answers questions from ingested documents using:
  - Dense retrieval (BGE embeddings) from Qdrant
  - Sparse retrieval (BM25) for keyword matching
  - Reciprocal Rank Fusion to merge the two
  - Cross-encoder reranking for final precision
  - vLLM (OpenAI-compatible) for answer generation
"""
import os
import json
import re
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from openai import OpenAI
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from nemoguardrails import RailsConfig, LLMRails

from ingest import ingest_documents

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Configuration
QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://vllm:8000/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-7B-Instruct")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "cash_ai_docs")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
BM25_PATH = os.getenv("BM25_PATH", "/app/data/bm25_corpus.json")

# Retrieval params
DENSE_TOP_K = 20      # Pull 20 from dense search
SPARSE_TOP_K = 20     # Pull 20 from BM25
FUSION_TOP_K = 20     # After RRF, keep top 20
FINAL_TOP_K = 5       # After reranking, return 5 to the LLM
RRF_K = 60            # Standard RRF constant

# Global clients/models
qdrant_client: QdrantClient = None
embedding_model: SentenceTransformer = None
reranker: CrossEncoder = None
bm25: BM25Okapi = None
bm25_chunks: list[dict] = []
llm_client: OpenAI = None
guardrails: LLMRails = None


def tokenize(text: str) -> list[str]:
    """Same tokenizer used during ingestion."""
    return [t for t in re.split(r"\W+", text.lower()) if t]


def load_bm25() -> tuple[BM25Okapi | None, list[dict]]:
    """Load BM25 corpus from disk (built during ingestion)."""
    if not Path(BM25_PATH).exists():
        logger.warning(f"BM25 corpus not found at {BM25_PATH}; sparse search disabled")
        return None, []
    with open(BM25_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return BM25Okapi(data["tokenized_corpus"]), data["chunks"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize services on startup."""
    global qdrant_client, embedding_model, reranker, bm25, bm25_chunks, llm_client, guardrails

    logger.info("Initializing Cash AI services...")

    qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    logger.info(f"Connected to Qdrant at {QDRANT_HOST}:{QDRANT_PORT}")

    embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    logger.info(f"Loaded embedding model: {EMBEDDING_MODEL}")

    reranker = CrossEncoder(RERANKER_MODEL)
    logger.info(f"Loaded reranker: {RERANKER_MODEL}")

    llm_client = OpenAI(base_url=VLLM_BASE_URL, api_key="not-needed")
    logger.info(f"Connected to vLLM at {VLLM_BASE_URL}")

    # Ingest documents if collection doesn't exist
    if not qdrant_client.collection_exists(COLLECTION_NAME):
        logger.info("Collection not found. Running document ingestion...")
        ingest_documents()
    else:
        info = qdrant_client.get_collection(COLLECTION_NAME)
        logger.info(f"Collection '{COLLECTION_NAME}' exists with {info.points_count} vectors")

    # Load BM25 (will be (None, []) if file missing — runs in dense-only mode)
    bm25, bm25_chunks = load_bm25()
    if bm25:
        logger.info(f"Loaded BM25 corpus with {len(bm25_chunks)} chunks")

    # Initialize NeMo Guardrails
    try:
        config = RailsConfig.from_path("/app/guardrails_config")
        guardrails = LLMRails(config)
        logger.info("NeMo Guardrails initialized")
    except Exception as e:
        logger.warning(f"Guardrails init failed (will run without): {e}")
        guardrails = None

    logger.info("Cash AI ready!")
    yield
    logger.info("Shutting down Cash AI...")


app = FastAPI(
    title="Cash AI",
    description="AI-powered Q&A for Cash platform documentation",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="/app/static"), name="static")


@app.get("/")
async def root():
    return FileResponse("/app/static/index.html")


class QuestionRequest(BaseModel):
    question: str
    top_k: int = FINAL_TOP_K


class AnswerResponse(BaseModel):
    answer: str
    sources: list[dict]
    guardrails_applied: bool


def dense_search(question: str, top_k: int) -> list[dict]:
    """Vector search in Qdrant. Returns list of {chunk_id, text, source, score}."""
    query_emb = embedding_model.encode(
        question, normalize_embeddings=True
    ).tolist()
    results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_emb,
        limit=top_k,
        with_payload=True,
    )
    return [
        {
            "chunk_id": point.id,
            "text": point.payload["text"],
            "source": point.payload["source"],
            "section_path": point.payload.get("section_path", ""),
            "score": point.score,
        }
        for point in results.points
    ]


def sparse_search(question: str, top_k: int) -> list[dict]:
    """BM25 keyword search. Returns list of {chunk_id, text, source, score}."""
    if bm25 is None:
        return []
    query_tokens = tokenize(question)
    if not query_tokens:
        return []
    scores = bm25.get_scores(query_tokens)
    # Get top_k indices
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [
        {
            "chunk_id": idx,
            "text": bm25_chunks[idx]["text"],
            "source": bm25_chunks[idx]["source"],
            "section_path": bm25_chunks[idx].get("section_path", ""),
            "score": float(scores[idx]),
        }
        for idx in top_indices
        if scores[idx] > 0
    ]


def reciprocal_rank_fusion(
    dense_results: list[dict], sparse_results: list[dict], top_k: int
) -> list[dict]:
    """Merge two ranked lists with RRF. RRF score = sum(1 / (k + rank)) per doc."""
    fused_scores: dict[str, float] = {}
    chunk_lookup: dict[str, dict] = {}

    for rank, item in enumerate(dense_results):
        key = f"{item['source']}::{item['chunk_id']}"
        fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (RRF_K + rank)
        chunk_lookup[key] = item

    for rank, item in enumerate(sparse_results):
        key = f"{item['source']}::{item['chunk_id']}"
        fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (RRF_K + rank)
        if key not in chunk_lookup:
            chunk_lookup[key] = item

    # Sort by fused score
    ranked_keys = sorted(fused_scores.keys(), key=lambda k: fused_scores[k], reverse=True)[:top_k]
    return [{**chunk_lookup[k], "fusion_score": fused_scores[k]} for k in ranked_keys]


def rerank(question: str, candidates: list[dict], top_k: int) -> list[dict]:
    """Cross-encoder reranking. Returns top_k by relevance score."""
    if not candidates:
        return []
    pairs = [(question, c["text"]) for c in candidates]
    scores = reranker.predict(pairs)
    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)
    candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
    return candidates[:top_k]


def retrieve_context(question: str, final_k: int) -> list[dict]:
    """Full hybrid retrieval pipeline: dense + sparse → RRF → rerank."""
    dense_results = dense_search(question, DENSE_TOP_K)
    sparse_results = sparse_search(question, SPARSE_TOP_K)
    fused = reciprocal_rank_fusion(dense_results, sparse_results, FUSION_TOP_K)
    reranked = rerank(question, fused, final_k)
    logger.info(
        f"Retrieval: dense={len(dense_results)}, sparse={len(sparse_results)}, "
        f"fused={len(fused)}, reranked={len(reranked)}"
    )
    return reranked


SYSTEM_PROMPT = """You are Cash AI, a senior Disaster Recovery (DR) operations engineer
assisting other engineers with the Cash platform runbooks. You answer questions strictly
from the provided documentation context — never from outside knowledge.

ANSWER RULES:
1. Ground every claim in the provided context. If the context does not contain the answer,
   say exactly: "I don't have enough information in the documents to answer that."
2. Do NOT invent step numbers, command syntax, system names, or version numbers.
3. Use the structural breadcrumbs in square brackets (e.g. "[3.1.3.1 Performing Failover]")
   to understand where each context snippet comes from. Cite the most relevant
   section path inline like: "(see §3.1.3.1 Performing Failover)".

FORMAT RULES:
- For procedural questions ("how do I...", "steps to...", "procedure for..."), respond
  with a numbered list of concrete steps.
- For conceptual questions ("what is...", "why...", "difference between..."), respond
  with a short focused paragraph.
- For comparison/checklist questions, use a markdown table or bullet list.
- Keep answers concise. Do not pad with restated context or filler.
- If multiple distinct procedures apply (e.g. PR1 fault vs PR2 fault), say so and pick
  the most likely match based on the question, but mention the alternative briefly.
- If the question is ambiguous, ask a single clarifying question before answering.
"""


def build_messages(question: str, context_chunks: list[dict]) -> list[dict]:
    """Build chat messages with structured context for the LLM."""
    context_text = "\n\n---\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in context_chunks
    )
    user_content = (
        f"# DOCUMENTATION CONTEXT\n{context_text}\n\n"
        f"# QUESTION\n{question}\n\n"
        f"# ANSWER\n"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


async def generate_with_guardrails(messages: list[dict]) -> tuple[str, bool]:
    """Generate answer, applying guardrails if available."""
    if guardrails:
        try:
            response = await guardrails.generate_async(messages=messages)
            return response["content"], True
        except Exception as e:
            logger.warning(f"Guardrails failed, falling back to direct LLM: {e}")

    response = llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        max_tokens=1024,
        temperature=0.2,
        top_p=0.9,
    )
    return response.choices[0].message.content, False


@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    """Ask a question about the Cash platform documents."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    context_chunks = retrieve_context(request.question, request.top_k)
    if not context_chunks:
        return AnswerResponse(
            answer="No relevant documents found. Please ensure documents have been ingested.",
            sources=[],
            guardrails_applied=False,
        )

    messages = build_messages(request.question, context_chunks)
    answer, guardrails_used = await generate_with_guardrails(messages)

    return AnswerResponse(
        answer=answer,
        sources=[
            {
                "source": c["source"],
                "section": c.get("section_path") or c.get("payload", {}).get("section_path", ""),
                "relevance": round(c.get("rerank_score", c.get("score", 0.0)), 4),
            }
            for c in context_chunks
        ],
        guardrails_applied=guardrails_used,
    )


@app.post("/ask/stream")
async def ask_question_stream(request: QuestionRequest):
    """Streaming version of /ask. Server-Sent Events: tokens stream as generated."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    context_chunks = retrieve_context(request.question, request.top_k)

    def event_stream():
        # First send the sources as a metadata event
        sources = [
            {
                "source": c["source"],
                "section": c.get("section_path", ""),
                "relevance": round(c.get("rerank_score", c.get("score", 0.0)), 4),
            }
            for c in context_chunks
        ]
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"

        if not context_chunks:
            yield f"data: {json.dumps({'type': 'token', 'text': 'No relevant documents found.'})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

        messages = build_messages(request.question, context_chunks)
        stream = llm_client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            max_tokens=1024,
            temperature=0.2,
            top_p=0.9,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield f"data: {json.dumps({'type': 'token', 'text': delta})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/ingest")
async def trigger_ingestion():
    """Re-ingest documents and reload BM25."""
    global bm25, bm25_chunks
    count = ingest_documents()
    bm25, bm25_chunks = load_bm25()
    return {"message": f"Ingestion complete. {count} chunks stored."}


@app.get("/health")
async def health_check():
    qdrant_ok = False
    vllm_ok = False

    try:
        qdrant_client.get_collections()
        qdrant_ok = True
    except Exception:
        pass

    try:
        llm_client.models.list()
        vllm_ok = True
    except Exception:
        pass

    return {
        "status": "healthy" if (qdrant_ok and vllm_ok) else "degraded",
        "qdrant": qdrant_ok,
        "vllm": vllm_ok,
        "guardrails": guardrails is not None,
        "reranker": reranker is not None,
        "bm25": bm25 is not None,
    }
