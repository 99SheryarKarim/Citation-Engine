from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile, status

from ..database import Database
from ..ingestion import DocumentTooLarge, DuplicateDocument, EmptyDocument, UnsupportedFileType
from ..schemas import ChunkContextOut, ChunkOut, DocumentOut, IngestOut
from ..services import Services
from .deps import get_services

router = APIRouter(prefix="/api", tags=["documents"])

DOC_COLS = "id, filename, title, mime_type, size_bytes, num_pages, num_chunks, created_at"
CHUNK_COLS = "id, document_id, chunk_index, text, section_title, page_start, page_end, char_start, char_end, token_count"


def _get_document(svc: Services, document_id: int) -> DocumentOut:
    with svc.db.connect() as conn:
        row = conn.execute(f"SELECT {DOC_COLS} FROM documents WHERE id = ?", (document_id,)).fetchone()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return DocumentOut(**dict(row))


@router.post("/documents", response_model=IngestOut, status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...), svc: Services = Depends(get_services)) -> IngestOut:
    """Upload a PDF, Markdown or TXT file; it is parsed, chunked, embedded and indexed synchronously."""
    limit = svc.pipeline.max_bytes
    data = await file.read(limit + 1)
    try:
        result = svc.pipeline.ingest(file.filename or "upload", data)
    except UnsupportedFileType as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc)) from exc
    except DocumentTooLarge as exc:
        raise HTTPException(413, str(exc)) from exc
    except DuplicateDocument as exc:
        raise HTTPException(
            status.HTTP_409_CONFLICT, {"message": "This file has already been added", "document_id": exc.document_id}
        ) from exc
    except (EmptyDocument, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    doc = _get_document(svc, result.document_id)
    return IngestOut(**doc.model_dump(), timings_ms={k: round(v, 3) for k, v in result.timings_ms.items()})


@router.get("/documents", response_model=list[DocumentOut])
def list_documents(svc: Services = Depends(get_services)) -> list[DocumentOut]:
    with svc.db.connect() as conn:
        rows = conn.execute(f"SELECT {DOC_COLS} FROM documents ORDER BY created_at DESC, id DESC").fetchall()
    return [DocumentOut(**dict(r)) for r in rows]


@router.get("/documents/{document_id}", response_model=DocumentOut)
def get_document(document_id: int, svc: Services = Depends(get_services)) -> DocumentOut:
    return _get_document(svc, document_id)


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: int, svc: Services = Depends(get_services)) -> Response:
    with svc.db.connect() as conn:
        exists = conn.execute("SELECT 1 FROM documents WHERE id = ?", (document_id,)).fetchone()
        if not exists:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))  # fires FTS triggers
        conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        Database.bump_corpus_version(conn)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/documents/{document_id}/chunks", response_model=list[ChunkOut])
def list_chunks(
    document_id: int,
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    svc: Services = Depends(get_services),
) -> list[ChunkOut]:
    _get_document(svc, document_id)
    with svc.db.connect() as conn:
        rows = conn.execute(
            f"SELECT {CHUNK_COLS} FROM chunks WHERE document_id = ? ORDER BY chunk_index LIMIT ? OFFSET ?",
            (document_id, limit, offset),
        ).fetchall()
    return [ChunkOut(**dict(r)) for r in rows]


@router.get("/chunks/{chunk_id}", response_model=ChunkContextOut)
def get_chunk(
    chunk_id: int,
    context: int = Query(600, ge=0, le=5000, description="Characters of surrounding context"),
    svc: Services = Depends(get_services),
) -> ChunkContextOut:
    """A chunk plus the surrounding document text, for the source inspector."""
    with svc.db.connect() as conn:
        row = conn.execute(f"SELECT {CHUNK_COLS} FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        if row is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Chunk not found")
        doc = conn.execute(f"SELECT {DOC_COLS}, content FROM documents WHERE id = ?", (row["document_id"],)).fetchone()
    content = doc["content"]
    start = max(0, row["char_start"] - context)
    end = min(len(content), row["char_end"] + context)
    doc_out = DocumentOut(**{k: doc[k] for k in DocumentOut.model_fields})
    return ChunkContextOut(
        chunk=ChunkOut(**dict(row)),
        document=doc_out,
        context_start=start,
        before=content[start : row["char_start"]],
        after=content[row["char_end"] : end],
    )
