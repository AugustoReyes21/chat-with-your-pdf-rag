from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path

import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pypdf import PdfReader

from app.config import settings


class RAGError(Exception):
    """Controlled exception for expected RAG workflow errors."""


class RAGService:
    def __init__(self) -> None:
        self.settings = settings
        self.settings.storage_dir.mkdir(parents=True, exist_ok=True)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def process_pdf(self, pdf_bytes: bytes, filename: str) -> dict:
        client = self._get_client()
        started_at = time.perf_counter()
        safe_name = Path(filename or "document.pdf").name
        document_id = uuid.uuid4().hex[:12]
        document_dir = self.settings.storage_dir / document_id
        document_dir.mkdir(parents=True, exist_ok=True)

        pdf_path = document_dir / safe_name
        pdf_path.write_bytes(pdf_bytes)

        extracted_pages, total_pages = self._extract_text_from_pdf(pdf_path)
        chunks = self._build_chunks(extracted_pages)

        if not chunks:
            raise RAGError(
                "No fue posible generar fragmentos del PDF. Verifica que el archivo tenga texto legible."
            )

        vectors = self._embed_texts(client, [chunk["text"] for chunk in chunks])
        index = self._build_faiss_index(vectors)

        faiss.write_index(index, str(document_dir / "index.faiss"))
        (document_dir / "chunks.json").write_text(
            json.dumps(chunks, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        metadata = {
            "document_id": document_id,
            "filename": safe_name,
            "pdf_path": str(pdf_path),
            "total_pages": total_pages,
            "total_chunks": len(chunks),
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
            "embedding_model": self.settings.embedding_model,
            "vector_store": "FAISS (IndexFlatIP con similitud coseno)",
        }
        (document_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        processing_seconds = round(time.perf_counter() - started_at, 2)
        preview = " ".join(chunk["text"] for chunk in chunks[:2])[:260]

        return {
            **metadata,
            "processing_seconds": processing_seconds,
            "text_preview": preview,
        }

    def answer_question(self, document_id: str, question: str, top_k: int | None = None) -> dict:
        client = self._get_client()
        question = question.strip()
        if not question:
            raise RAGError("La pregunta no puede ir vacía.")

        bundle = self._load_document_bundle(document_id)
        requested_top_k = top_k or self.settings.top_k
        requested_top_k = min(requested_top_k, len(bundle["chunks"]))

        query_vector = self._embed_texts(client, [question])
        scores, indices = bundle["index"].search(query_vector, requested_top_k)

        retrieved_chunks: list[dict] = []
        for score, index in zip(scores[0], indices[0], strict=False):
            if index < 0:
                continue
            chunk = bundle["chunks"][int(index)]
            retrieved_chunks.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "page_number": chunk["page_number"],
                    "score": round(float(score), 4),
                    "text": chunk["text"],
                }
            )

        enough_context = bool(
            retrieved_chunks
            and retrieved_chunks[0]["score"] >= self.settings.min_similarity
        )

        if enough_context:
            answer = self._generate_answer(client, question, retrieved_chunks)
        else:
            answer = (
                "No encontré suficiente contexto en el PDF para responder con seguridad. "
                "Intenta reformular la pregunta o usar un documento con más información relevante."
            )

        return {
            "answer": answer,
            "enough_context": enough_context,
            "question": question,
            "retrieved_chunks": retrieved_chunks,
            "chat_model": self.settings.chat_model,
        }

    def _get_client(self) -> OpenAI:
        if not self.settings.openai_api_key:
            raise RAGError(
                "Falta configurar OPENAI_API_KEY. Copia .env.example a .env y agrega tu llave."
            )
        return OpenAI(api_key=self.settings.openai_api_key)

    def _extract_text_from_pdf(self, pdf_path: Path) -> tuple[list[dict], int]:
        try:
            reader = PdfReader(str(pdf_path))
        except Exception as exc:
            raise RAGError("No se pudo abrir el PDF. Verifica que el archivo no esté dañado.") from exc

        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise RAGError(
                    "El PDF está protegido o cifrado y no se pudo procesar."
                ) from exc

        extracted_pages: list[dict] = []
        for page_number, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned_text = self._clean_text(raw_text)
            if cleaned_text:
                extracted_pages.append(
                    {"page_number": page_number, "text": cleaned_text}
                )

        if not extracted_pages:
            raise RAGError(
                "No se extrajo texto del PDF. Si el archivo es una imagen escaneada, necesitarías OCR."
            )

        return extracted_pages, len(reader.pages)

    def _build_chunks(self, extracted_pages: list[dict]) -> list[dict]:
        chunks: list[dict] = []
        for page in extracted_pages:
            page_chunks = self.splitter.split_text(page["text"])
            for index, chunk_text in enumerate(page_chunks, start=1):
                clean_chunk = chunk_text.strip()
                if not clean_chunk:
                    continue
                chunks.append(
                    {
                        "chunk_id": f"p{page['page_number']}-c{index}",
                        "page_number": page["page_number"],
                        "text": clean_chunk,
                    }
                )
        return chunks

    def _embed_texts(self, client: OpenAI, texts: list[str], batch_size: int = 64) -> np.ndarray:
        all_embeddings: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = client.embeddings.create(
                model=self.settings.embedding_model,
                input=batch,
            )
            all_embeddings.extend(item.embedding for item in response.data)

        vectors = np.array(all_embeddings, dtype=np.float32)
        return self._normalize(vectors)

    def _build_faiss_index(self, vectors: np.ndarray) -> faiss.IndexFlatIP:
        if vectors.ndim != 2 or vectors.shape[0] == 0:
            raise RAGError("No se pudieron construir los vectores del documento.")

        dimension = int(vectors.shape[1])
        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)
        return index

    def _generate_answer(
        self, client: OpenAI, question: str, retrieved_chunks: list[dict]
    ) -> str:
        context_blocks = []
        for chunk in retrieved_chunks:
            context_blocks.append(
                (
                    f"[Chunk {chunk['chunk_id']} | página {chunk['page_number']} | "
                    f"score {chunk['score']:.4f}]\n{chunk['text']}"
                )
            )
        context = "\n\n".join(context_blocks)

        response = client.chat.completions.create(
            model=self.settings.chat_model,
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Eres un asistente para preguntas y respuestas sobre PDFs. "
                        "Responde solamente con base en el contexto recuperado. "
                        "Si el contexto es insuficiente, dilo explícitamente y no inventes datos. "
                        "Responde en español y menciona páginas cuando sea útil."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Pregunta del usuario:\n{question}\n\n"
                        f"Contexto recuperado del PDF:\n{context}\n\n"
                        "Elabora una respuesta breve, clara y basada solo en ese contexto."
                    ),
                },
            ],
        )
        message = response.choices[0].message.content or ""
        return message.strip()

    def _load_document_bundle(self, document_id: str) -> dict:
        document_dir = self.settings.storage_dir / document_id
        if not document_dir.exists():
            raise RAGError(
                "No se encontró el documento procesado. Sube y procesa el PDF nuevamente."
            )

        metadata_path = document_dir / "metadata.json"
        chunks_path = document_dir / "chunks.json"
        index_path = document_dir / "index.faiss"

        if not metadata_path.exists() or not chunks_path.exists() or not index_path.exists():
            raise RAGError(
                "El almacenamiento vectorial del documento está incompleto. Procesa el PDF otra vez."
            )

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        index = faiss.read_index(str(index_path))

        return {"metadata": metadata, "chunks": chunks, "index": index}

    @staticmethod
    def _clean_text(raw_text: str) -> str:
        text = raw_text.replace("\x00", " ").strip()
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

