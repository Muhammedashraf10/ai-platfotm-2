"""
Document ingestion pipeline for Cash AI.
Reads .docx files from /app/docs, performs hierarchical structure-aware chunking
(uses Word headings as semantic boundaries), embeds with a high-quality model,
and stores vectors in Qdrant. Also writes a BM25 corpus for hybrid search.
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

CHUNK_SIZE = 600
CHUNK_OVERLAP = 120


def is_heading(paragraph) -> int | None:
    """Return heading level (1-9) if paragraph is a heading, else None."""
    style = (paragraph.style.name or "").lower()
    if style.startswith("heading"):
        try:
            return int(style.split()[-1])
        except ValueError:
            return 1
    return None


def extract_sections_from_docx(file_path: str) -> list[dict]:
    """
    Walk through paragraphs and tables in order, tracking the heading hierarchy.
    Returns list of {section_path, text} where section_path is the breadcrumb
    of all enclosing headings (e.g. "3.1 DR Operation > 3.1.3 Failover from PR1").
    """
    doc = Document(file_path)
    heading_stack: list[tuple[int, str]] = []  # (level, text)
    sections: list[dict] = []
    current_text_buffer: list[str] = []

    def flush(path_label: str):
        if current_text_buffer:
            body = "\n".join(current_text_buffer).strip()
            if body:
                sections.append({"section_path": path_label, "text": body})
            current_text_buffer.clear()

    def current_path() -> str:
        return " > ".join(h[1] for h in heading_stack) if heading_stack else "(intro)"

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        level = is_heading(para)
        if level is not None:
            # New heading -> flush current buffer under previous path
            flush(current_path())
            # Pop stack to current heading level
            heading_stack = [h for h in heading_stack if h[0] < level]
            heading_stack.append((level, text))
        else:
            current_text_buffer.append(text)

    # Tables: attach to the last known section
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                current_text_buffer.append(row_text)

    flush(current_path())
    return sections


def split_section(section: dict, source: str) -> list[dict]:
    """Split a section's text into chunks that retain the section_path metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
    )
    pieces = splitter.split_text(section["text"])
    chunks = []
    for i, piece in enumerate(pieces):
        # Prepend the section path to the chunk text so both the embedding and
        # the LLM see the structural context.
        chunk_text = f"[{section['section_path']}]\n{piece}"
        chunks.append({
            "text": chunk_text,
            "source": source,
            "section_path": section["section_path"],
            "chunk_index": i,
        })
    return chunks


def tokenize(text: str) -> list[str]:
    return [t for t in re.split(r"\W+", text.lower()) if t]


def ingest_documents() -> int:
    logger.info(f"Starting document ingestion from {DOCS_DIR}")

    docs_path = Path(DOCS_DIR)
    docx_files = list(docs_path.glob("*.docx"))
    if not docx_files:
        logger.warning(f"No .docx files found in {DOCS_DIR}")
        return 0

    logger.info(f"Found {len(docx_files)} .docx file(s)")

    all_chunks: list[dict] = []
    for docx_file in docx_files:
        logger.info(f"Processing: {docx_file.name}")
        sections = extract_sections_from_docx(str(docx_file))
        logger.info(f"  -> {len(sections)} sections detected")
        for section in sections:
            all_chunks.extend(split_section(section, source=docx_file.name))
        logger.info(f"  -> {len(all_chunks)} total chunks (cumulative)")

    if not all_chunks:
        logger.warning("No text extracted from documents")
        return 0

    # ---- Dense embeddings ----
    logger.info(f"Generating embeddings with {EMBEDDING_MODEL}...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        batch_size=32,
        normalize_embeddings=True,
    )
    vector_size = embeddings.shape[1]

    # ---- Qdrant ----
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
                "section_path": all_chunks[i]["section_path"],
                "chunk_index": all_chunks[i]["chunk_index"],
            },
        )
        for i in range(len(all_chunks))
    ]
    for start in range(0, len(points), 100):
        client.upsert(collection_name=COLLECTION_NAME, points=points[start : start + 100])

    # ---- BM25 corpus ----
    logger.info("Building BM25 corpus...")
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
