"""REST API:  uv run uvicorn api:app"""
import tempfile
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field
from pypdf.errors import PyPdfError

from rag import pipeline
from rag.ingest import ingest

app = FastAPI(title="PDF RAG")
get_graph = lru_cache(maxsize=16)(pipeline.load)


class Ask(BaseModel):
    doc_id: str = Field(pattern=r"^doc-[0-9a-f]{16}$")
    question: str = Field(min_length=1, max_length=1000)


@app.post("/upload")
def upload(file: UploadFile):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "upload.pdf"
        path.write_bytes(file.file.read())
        if not path.read_bytes().startswith(b"%PDF"):
            raise HTTPException(400, "Not a PDF file")
        try:
            return {"doc_id": ingest(path)}
        except (ValueError, PyPdfError) as error:
            raise HTTPException(400, str(error))


@app.post("/ask")
def ask(body: Ask):
    try:
        graph = get_graph(body.doc_id)
    except ValueError as error:
        raise HTTPException(404, str(error))
    result = graph.invoke({"question": body.question})
    return {key: result[key] for key in ("answer", "pages", "steps")}
