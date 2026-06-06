# Cash AI — Document Q&A Platform

A self-hosted Retrieval-Augmented Generation (RAG) system that lets you ask natural-language questions against your internal `.docx` documents and receive grounded, cited answers. Built for Disaster Recovery runbooks and Mobile Money operational documentation, but works with any Word documents.

## What it does

You upload `.docx` files, and Cash AI lets your team query them through a chat interface. Instead of searching PDFs or scrolling runbooks, engineers type questions like *"What are the steps for failover from PR1?"* and get precise, step-by-step answers with section citations and source relevance scores.

Every answer is grounded exclusively in the ingested documents — the system is configured to refuse to speculate or answer from general knowledge.

## Architecture

```
Browser → FastAPI (port 8080) → Hybrid Retrieval → vLLM (Qwen2.5-7B)
                                       ↑
                          Qdrant (dense) + BM25 (sparse)
                          + Cross-encoder reranking
                          + NeMo Guardrails
```

Three Docker services:

| Service | Image | Purpose |
|---|---|---|
| `qdrant` | `qdrant/qdrant:v1.12.4` | Vector database for semantic search |
| `vllm` | `vllm/vllm-openai:v0.8.3` | GPU-accelerated LLM inference (Qwen2.5-7B) |
| `cashai-app` | Built from `app/Dockerfile` | FastAPI app, retrieval logic, web UI |

## Retrieval Pipeline

1. **Dense search** — question is embedded with `BAAI/bge-base-en-v1.5` and queried against Qdrant (top 20)
2. **Sparse search** — BM25 keyword matching against the same corpus (top 20)
3. **Reciprocal Rank Fusion** — the two ranked lists are merged into a single fused ranking (top 20)
4. **Cross-encoder reranking** — `BAAI/bge-reranker-base` scores each candidate against the question; top 5 are sent to the LLM
5. **Answer generation** — Qwen2.5-7B-Instruct generates an answer from the top 5 chunks, citing section paths inline

## Document Ingestion

The ingestion pipeline (`app/ingest.py`) reads `.docx` files from `/app/docs` and:

- Parses Word heading styles to reconstruct the document hierarchy
- Splits content into ~600-character chunks with 120-character overlap
- Prepends the section breadcrumb (e.g. `[3.1 DR Operation > 3.1.3 Failover from PR1]`) to every chunk so the LLM sees structural context
- Stores embeddings in Qdrant and writes a BM25 corpus to disk

Ingestion runs automatically on first startup if the Qdrant collection doesn't exist. You can re-trigger it via `POST /ingest`.

## Guardrails

[NeMo Guardrails](https://github.com/NVIDIA/NeMo-Guardrails) enforces:

- **Topic relevance** — off-topic questions (weather, jokes, etc.) are refused
- **Jailbreak detection** — prompt injection attempts are blocked
- **Response relevance** — answers that drift from the context are suppressed
- **Hallucination check** — responses not grounded in retrieved passages are blocked

## API

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Chat web UI |
| `/ask` | POST | Ask a question; returns full answer + sources |
| `/ask/stream` | POST | Streaming version via Server-Sent Events |
| `/ingest` | POST | Re-ingest documents and rebuild BM25 index |
| `/health` | GET | Status of Qdrant, vLLM, guardrails, reranker, BM25 |
| `/docs` | GET | FastAPI Swagger UI |

**Request body for `/ask` and `/ask/stream`:**
```json
{ "question": "What is the failover procedure?", "top_k": 5 }
```

**Response from `/ask`:**
```json
{
  "answer": "...",
  "sources": [
    { "source": "runbook.docx", "section": "3.1.3 Failover from PR1", "relevance": 0.9231 }
  ],
  "guardrails_applied": true
}
```

## Requirements

- **Hardware**: NVIDIA GPU with ≥16GB VRAM (designed for `g6d.2xlarge` with NVIDIA L4 24GB)
- **Software**: Docker with NVIDIA Container Toolkit, Docker Compose v2

## Deployment

### AWS EC2 (from Windows)

1. Launch a `g6d.2xlarge` instance (Ubuntu 22.04)
2. Place your `.pem` key in the project directory as `My-POC2.pem`
3. Place `.docx` documents in the `doc/` folder
4. Update `EC2_IP` in `deploy.ps1` if needed, then run:

```powershell
.\deploy.ps1
```

This uploads all files, installs Docker + NVIDIA drivers, and starts the stack.

### Local / Manual

```bash
# Place .docx files in ./docs/
docker compose up -d
```

Then open `http://localhost:8080`.

> **Note:** vLLM takes 3–5 minutes to load the model on first start. Monitor with:
> ```bash
> docker compose logs -f vllm
> ```

## Configuration

All settings are environment variables in `docker-compose.yml`:

| Variable | Default | Description |
|---|---|---|
| `MODEL_NAME` | `Qwen/Qwen2.5-7B-Instruct` | vLLM model to serve |
| `EMBEDDING_MODEL` | `BAAI/bge-base-en-v1.5` | Sentence embedding model |
| `RERANKER_MODEL` | `BAAI/bge-reranker-base` | Cross-encoder reranker |
| `COLLECTION_NAME` | `cash_ai_docs` | Qdrant collection name |
| `DOCS_DIR` | `/app/docs` | Directory with `.docx` files |
| `HF_TOKEN` | _(empty)_ | Hugging Face token for gated models |

## Project Structure

```
├── app/
│   ├── main.py              # FastAPI app, retrieval logic, endpoints
│   ├── ingest.py            # Document ingestion pipeline
│   ├── requirements.txt
│   ├── Dockerfile
│   └── static/index.html    # Chat UI
├── guardrails_config/
│   ├── config.yml           # NeMo Guardrails configuration
│   └── rails/input.co       # Guardrails flow definitions (Colang)
├── doc/                     # Put your .docx files here
├── docker-compose.yml
├── deploy.ps1               # Windows → EC2 deployment script
├── setup_ec2.sh             # EC2 instance bootstrapper
├── start.sh
└── status.sh
```
