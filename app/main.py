"""
Cash AI - RAG Q&A Service with Guardrails
FastAPI application that answers questions from ingested documents
using Qdrant for retrieval and vLLM-served gemma for generation.
"""
import os
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from openai import OpenAI
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from nemoguardrails import RailsConfig, LLMRails

from ingest import ingest_documents

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Configuration from environment
QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://vllm:8000/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "google/gemma-3-27b-it")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "cash_ai_docs")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
TOP_K = 5

# Global clients
qdrant_client: QdrantClient = None
embedding_model: SentenceTransformer = None
llm_client: OpenAI = None
guardrails: LLMRails = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize services on startup."""
    global qdrant_client, embedding_model, llm_client, guardrails

    logger.info("Initializing Cash AI services...")

    # Qdrant client
    qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    logger.info(f"Connected to Qdrant at {QDRANT_HOST}:{QDRANT_PORT}")

    # Embedding model
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    logger.info(f"Loaded embedding model: {EMBEDDING_MODEL}")

    # OpenAI-compatible client pointing to vLLM
    llm_client = OpenAI(base_url=VLLM_BASE_URL, api_key="not-needed")
    logger.info(f"Connected to vLLM at {VLLM_BASE_URL}")

    # Ingest documents if collection doesn't exist
    if not qdrant_client.collection_exists(COLLECTION_NAME):
        logger.info("Collection not found. Running document ingestion...")
        count = ingest_documents()
        logger.info(f"Ingested {count} document chunks")
    else:
        info = qdrant_client.get_collection(COLLECTION_NAME)
        logger.info(f"Collection '{COLLECTION_NAME}' exists with {info.points_count} vectors")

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
    version="1.0.0",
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
    top_k: int = TOP_K


class AnswerResponse(BaseModel):
    answer: str
    sources: list[dict]
    guardrails_applied: bool


def retrieve_context(question: str, top_k: int) -> list[dict]:
    """Retrieve relevant document chunks from Qdrant."""
    query_embedding = embedding_model.encode(question).tolist()
    results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=top_k,
        with_payload=True,
    )
    return [
        {
            "text": point.payload["text"],
            "source": point.payload["source"],
            "score": point.score,
        }
        for point in results.points
    ]


def build_prompt(question: str, context_chunks: list[dict]) -> str:
    """Build the RAG prompt with retrieved context."""
    context_text = "\n\n---\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in context_chunks
    )
    return f"""You are the Cash AI assistant. Answer the question based ONLY on the provided context.
If the answer cannot be found in the context, say "I don't have enough information in the documents to answer that."
Do not make up information.

CONTEXT:
{context_text}

QUESTION: {question}

ANSWER:"""


async def generate_with_guardrails(prompt: str) -> tuple[str, bool]:
    """Generate answer, applying guardrails if available."""
    if guardrails:
        try:
            response = await guardrails.generate_async(prompt=prompt)
            return response["content"], True
        except Exception as e:
            logger.warning(f"Guardrails failed, falling back to direct LLM: {e}")

    # Direct LLM call via vLLM OpenAI-compatible API
    response = llm_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1024,
        temperature=0.3,
    )
    return response.choices[0].message.content, False


@app.post("/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    """Ask a question about the Cash platform documents."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    # Retrieve relevant context
    context_chunks = retrieve_context(request.question, request.top_k)
    if not context_chunks:
        return AnswerResponse(
            answer="No relevant documents found. Please ensure documents have been ingested.",
            sources=[],
            guardrails_applied=False,
        )

    # Build prompt and generate
    prompt = build_prompt(request.question, context_chunks)
    answer, guardrails_used = await generate_with_guardrails(prompt)

    return AnswerResponse(
        answer=answer,
        sources=[{"source": c["source"], "relevance": round(c["score"], 4)} for c in context_chunks],
        guardrails_applied=guardrails_used,
    )


@app.post("/ingest")
async def trigger_ingestion():
    """Re-ingest documents from the docs directory."""
    count = ingest_documents()
    return {"message": f"Ingestion complete. {count} chunks stored."}


@app.get("/health")
async def health_check():
    """Health check endpoint."""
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
    }
