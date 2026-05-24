"""
Document ingestion pipeline for Cash AI.
Reads .docx files from /app/docs, chunks them semantically, embeds with a
high-quality model (bge-base-en-v1.5 by default), and stores vectors in Qdrant.
Also writes a BM25 corpus (as JSON tokens) to disk for hybrid search.
"""
import os
import json
import logging
import re
from pathlib import Path

from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "cash_ai_docs")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
DOCS_DIR = os.getenv("DOCS_DIR", "/app/docs")
BM25_PATH = os.getenv("BM25_PATH", "/app/data/bm25_corpus.json")

# Smaller, more focused chunks improve retrieval precision for technical docs
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def extract_text_from_docx(file_path: str) -> str:
    """Extract all text from a .docx file (paragraphs + tables)."""
    doc = Document(file_path)
    parts = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)
    return "\n".join(parts)


def chunk_text(text: str, source: str) -> list[dict]:
    """Split text into chunks with metadata. Smaller chunks = better precision."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
    )
    chunks = splitter.split_text(text)
    return [
        {"text": chunk, "source": source, "chunk_index": i}
        for i, chunk in enumerate(chunks)
    ]


def tokenize(text: str) -> list[str]:
    """Simple tokenizer for BM25: lowercase + split on non-alphanumeric."""
    return [t for t in re.split(r"\W+", text.lower()) if t]


def ingest_documents() -> int:
    """Ingest all .docx files from DOCS_DIR. Returns count of chunks stored."""
    logger.info(f"Starting document ingestion from {DOCS_DIR}")

    docs_path = Path(DOCS_DIR)
    docx_files = list(docs_path.glob("*.docx"))
    if not docx_files:
        logger.warning(f"No .docx files found in {DOCS_DIR}")
        return 0

    logger.info(f"Found {len(docx_files)} .docx file(s)")

    all_chunks = []
    for docx_file in docx_files:
        logger.info(f"Processing: {docx_file.name}")
        text = extract_text_from_docx(str(docx_file))
        chunks = chunk_text(text, source=docx_file.name)
        all_chunks.extend(chunks)
        logger.info(f"  -> {len(chunks)} chunks extracted")

    if not all_chunks:
        logger.warning("No text extracted from documents")
        return 0

    # ---- Dense embeddings ----
    logger.info(f"Generating embeddings with {EMBEDDING_MODEL}...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    texts = [c["text"] for c in all_chunks]
    # BGE models recommend normalizing embeddings for cosine similarity
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        batch_size=32,
        normalize_embeddings=True,
    )
    vector_size = embeddings.shape[1]

    # ---- Qdrant: recreate collection and upsert ----
    logger.info(f"Connecting to Qdrant at {QDRANT_HOST}:{QDRANT_PORT}")
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=i,
            vector=embeddings[i].tolist(),
            payload={
                "text": all_chunks[i]["text"],
                "source": all_chunks[i]["source"],
                "chunk_index": all_chunks[i]["chunk_index"],
            },
        )
        for i in range(len(all_chunks))
    ]

    batch_size = 100
    for start in range(0, len(points), batch_size):
        client.upsert(collection_name=COLLECTION_NAME, points=points[start : start + batch_size])

    # ---- BM25 corpus (tokens + chunk text), JSON-serialized for safety ----
    logger.info("Building BM25 corpus (tokenized) for hybrid keyword search...")
    bm25_data = {
        "tokenized_corpus": [tokenize(c["text"]) for c in all_chunks],
        "chunks": all_chunks,
    }
    Path(BM25_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(BM25_PATH, "w", encoding="utf-8") as f:
        json.dump(bm25_data, f)
    logger.info(f"BM25 corpus saved to {BM25_PATH}")

    total = client.get_collection(COLLECTION_NAME).points_count
    logger.info(f"Ingestion complete. {total} vectors + BM25 corpus stored.")
    return total


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ingest_documents()
