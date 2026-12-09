"""PDF -> page-aware chunks -> vector store (Chroma)."""
import hashlib
from pathlib import Path

import chromadb
from pypdf import PdfReader

from rag import config, llm


def read_pages(pdf_path: str | Path) -> list[str]:
    return [page.extract_text() or "" for page in PdfReader(pdf_path).pages]


def chunk_pages(pages: list[str], size: int = config.CHUNK_WORDS,
                overlap: int = config.CHUNK_OVERLAP) -> list[dict]:
    """Split each page into overlapping word windows.

    A chunk never crosses a page, so every citation points to exactly one page.
    """
    chunks = []
    for page_number, text in enumerate(pages, start=1):
        words = text.split()
        for start in range(0, len(words), size - overlap):
            chunks.append({
                "id": f"p{page_number}-{start}",
                "page": page_number,
                "text": " ".join(words[start:start + size]),
            })
            if start + size >= len(words):
                break
    return chunks


def document_id(pdf_path: str | Path) -> str:
    """Same file and same settings give the same id, so we embed it only once."""
    digest = hashlib.sha256(Path(pdf_path).read_bytes())
    digest.update(f"{config.EMBED_MODEL}-{config.CHUNK_WORDS}-{config.CHUNK_OVERLAP}".encode())
    return "doc-" + digest.hexdigest()[:16]


def get_collection(doc_id: str):
    client = chromadb.PersistentClient(path=str(config.STORAGE_DIR))
    return client.get_or_create_collection(doc_id, metadata={"hnsw:space": "cosine"})


def ingest(pdf_path: str | Path) -> str:
    """Index a PDF and return its document id."""
    doc_id = document_id(pdf_path)
    chunks = chunk_pages(read_pages(pdf_path))
    if not chunks:
        raise ValueError("No text found. Scanned PDFs need OCR, which is not supported.")

    collection = get_collection(doc_id)
    if collection.count() != len(chunks):
        vectors = llm.embed_documents([c["text"] for c in chunks])
        for start in range(0, len(chunks), 1000):  # Chroma limits the size of one write
            batch = chunks[start:start + 1000]
            collection.upsert(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                metadatas=[{"page": c["page"]} for c in batch],
                embeddings=vectors[start:start + 1000],
            )
    return doc_id
