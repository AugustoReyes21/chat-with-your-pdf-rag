from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import AskRequest, AskResponse, UploadResponse
from app.services.rag import RAGError, RAGService

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "app" / "static"

app = FastAPI(
    title="Chat with your PDF",
    description="Sistema web tipo RAG para consultar archivos PDF.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

rag_service = RAGService()


@app.get("/", include_in_schema=False)
async def root() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def healthcheck() -> dict:
    return {"status": "ok", "message": "API lista para procesar PDFs."}


@app.post("/api/documents/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)) -> UploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Debes seleccionar un archivo PDF.")
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Solo se permiten archivos PDF.")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="El archivo está vacío.")

    try:
        result = rag_service.process_pdf(file_bytes, file.filename)
    except RAGError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return UploadResponse(**result)


@app.post("/api/ask", response_model=AskResponse)
async def ask_question(payload: AskRequest) -> AskResponse:
    try:
        result = rag_service.answer_question(
            document_id=payload.document_id,
            question=payload.question,
            top_k=payload.top_k,
        )
    except RAGError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return AskResponse(**result)

