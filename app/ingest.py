"""
Document ingestion pipeline for Cash AI.
Reads .docx files from /app/docs, chunks them, embeds with sentence-transformers,
and stores vectors in Qdrant.
"""
import os
import logging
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
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DOCS_DIR = os.getenv("DOCS_DIR", "/app/docs")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def extract_text_from_docx(file_path: str) -> str:
    """Extract all text from a .docx file."""
    doc = Document(file_path)
    full_text = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            full_text.append(text)
    # Also extract text from tables
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                full_text.append(row_text)
    return "\n".join(full_text)


def chunk_text(text: str, source: str) -> list[dict]:
    """Split text into chunks with metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    return [
        {"text": chunk, "source": source, "chunk_index": i}
        for i, chunk in enumerate(chunks)
    ]


def ingest_documents() -> int:
    """Ingest all .docx files from DOCS_DIR into Qdrant. Returns count of vectors stored."""
    logger.info(f"Starting document ingestion from {DOCS_DIR}")

    # Collect all .docx files
    docs_path = Path(DOCS_DIR)
    docx_files = list(docs_path.glob("*.docx"))
    if not docx_files:
        logger.warning(f"No .docx files found in {DOCS_DIR}")
        return 0

    logger.info(f"Found {len(docx_files)} .docx file(s)")

    # Extract and chunk all documents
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

    # Generate embeddings
    logger.info(f"Generating embeddings with {EMBEDDING_MODEL}...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)
    vector_size = embeddings.shape[1]

    # Store in Qdrant
    logger.info(f"Connecting to Qdrant at {QDRANT_HOST}:{QDRANT_PORT}")
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    # Recreate collection
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )

    # Upsert points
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

    # Batch upsert (100 at a time)
    batch_size = 100
    for start in range(0, len(points), batch_size):
        batch = points[start : start + batch_size]
        client.upsert(collection_name=COLLECTION_NAME, points=batch)

    total = client.get_collection(COLLECTION_NAME).points_count
    logger.info(f"Ingestion complete. {total} vectors stored in '{COLLECTION_NAME}'")
    return total


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ingest_documents()
