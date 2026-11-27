"""FastAPI backend. Run: uvicorn api:app --port 8000"""
import logging
import mimetypes
from pathlib import Path
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from pypdf.errors import PdfReadError

import agent
import store
from config import ARTIFACT_DIR, DATA_DIR, UPLOAD_DIR
from ingest import build_chunks

log = logging.getLogger("api")
app = FastAPI(title="Agentic Knowledge Retrieval API")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_DOCUMENT_SUFFIXES = {".pdf", ".md", ".txt"}


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(default="default", min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")


class Source(BaseModel):
    n: int
    source: str
    page: int
    score: float


class ChatResponse(BaseModel):
    answer: str
    intent: str
    sources: list[Source]
    artifacts: list[str]
    trace: list[str]
    seconds: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        return agent.ask(req.question.strip(), req.session_id)
    except Exception:
        log.exception("agent failed")
        raise HTTPException(status_code=500, detail="The agent failed to answer. Check the server logs.")


@app.post("/documents", status_code=201)
async def upload_document(file: UploadFile = File(...)):
    raw_filename = file.filename or ""
    filename = Path(raw_filename.replace("\\", "/")).name
    if (
        not filename
        or filename in {".", ".."}
        or len(filename) > 255
        or any(char in '<>:"|?*' for char in filename)
        or any(ord(char) < 32 for char in filename)
    ):
        raise HTTPException(status_code=400, detail="A valid filename is required.")

    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_DOCUMENT_SUFFIXES:
        raise HTTPException(status_code=415, detail="Only PDF, Markdown, and text files are supported.")
    if (DATA_DIR / filename).exists():
        raise HTTPException(
            status_code=409,
            detail="A document with this name already exists in the read-only data directory.",
        )

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The uploaded file exceeds the 10 MiB limit.")
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=UPLOAD_DIR, prefix=".upload-", suffix=suffix, delete=False
        ) as temporary_file:
            temporary_file.write(content)
            temporary_path = Path(temporary_file.name)

        chunks = build_chunks(temporary_path, source_name=filename)
        if not chunks:
            raise HTTPException(status_code=422, detail="The document contains no readable text.")

        store.replace_source(filename, chunks)
        temporary_path.replace(UPLOAD_DIR / filename)
    except (UnicodeDecodeError, PdfReadError) as exc:
        raise HTTPException(status_code=422, detail="The document could not be parsed.") from exc
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    return {"filename": filename, "chunks": len(chunks), "status": "indexed"}


@app.get("/artifacts/{name}")
def artifact(name: str):
    safe = Path(name).name  # blocks path traversal like ../../secret
    path = ARTIFACT_DIR / safe
    if safe != name or not path.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(path, media_type=mimetypes.guess_type(safe)[0] or "application/octet-stream")
