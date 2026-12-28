"""Reuses the existing Stage 2–6 RAG pipeline for admin-uploaded PDFs."""

from __future__ import annotations

import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from ..models import UploadedDocument
from .chunking import ChunkingConfig, chunk_document_pages
from .document_loader import extract_text_from_pdf
from .document_storage import DocumentStorageBackend
from .embedding_service import EmbeddingConfig, embed_chunks, get_embedding_client
from .preprocessing import preprocess_all_pages
from .query_embedding import load_query_embedding_config
from .vector_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIRECTORY,
    add_embeddings_to_collection,
    get_chroma_client,
    get_or_create_collection,
)

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def ingest_uploaded_pdf(
    db: Session,
    doc_record: UploadedDocument,
    storage: DocumentStorageBackend,
    *,
    collection: Any | None = None,
    embedding_model: Any | None = None,
) -> UploadedDocument:
    """Run Stage 2 → 3 → 4 → 5 → 6 for a single uploaded PDF record."""
    doc_record.processing_status = "processing"
    doc_record.processing_error = None
    db.commit()

    chroma_doc_id = f"upload_{doc_record.id}"

    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            local_pdf = storage.materialize_local_path(
                doc_record.stored_file_location, Path(tmp_dir)
            )

            # Stage 2: Extract raw text page-by-page using PyMuPDF.
            extracted_pages = extract_text_from_pdf(
                local_pdf, category=doc_record.category
            )
            # Preserve the original display filename as source metadata.
            for page_rec in extracted_pages:
                page_rec["metadata"]["source"] = doc_record.original_filename
                page_rec["metadata"]["document_id"] = chroma_doc_id

            # Stage 3: Clean and normalize text safely.
            processed_pages, proc_errors = preprocess_all_pages(extracted_pages)
            if proc_errors:
                raise RuntimeError(
                    f"Preprocessing encountered {len(proc_errors)} error(s)."
                )

            # Stage 4: Structure-aware chunking with deterministic IDs.
            chunks, chunk_stats = chunk_document_pages(
                processed_pages, configuration=ChunkingConfig()
            )
            if chunk_stats.get("errors"):
                raise RuntimeError(
                    f"Chunking encountered {len(chunk_stats['errors'])} error(s)."
                )
            if not chunks:
                raise RuntimeError("No extractable text chunks were produced from the PDF.")

            # Ensure every chunk carries document_id so deletion targets only this PDF.
            for chunk in chunks:
                chunk["metadata"]["document_id"] = chroma_doc_id
                chunk["metadata"]["source"] = doc_record.original_filename

            # Stage 5: Embed chunks via Google Gemini Embeddings API.
            emb_cfg = load_query_embedding_config()
            env_emb = EmbeddingConfig.from_env()
            stage5_cfg = EmbeddingConfig(
                api_key=env_emb.api_key,
                model_name=emb_cfg.model_name,
                embedding_dimension=emb_cfg.expected_dimension,
                normalize_embeddings=emb_cfg.normalize_embeddings,
                batch_size=env_emb.batch_size,
                max_retries=env_emb.max_retries,
                retry_base_seconds=env_emb.retry_base_seconds,
                timeout_seconds=env_emb.timeout_seconds,
            )
            active_client = embedding_model or get_embedding_client(stage5_cfg)[0]
            embedded, emb_stats = embed_chunks(
                chunks,
                client=active_client,
                configuration=stage5_cfg,
            )
            if emb_stats.get("failed_chunks"):
                raise RuntimeError(
                    f"Embedding failed for {len(emb_stats['failed_chunks'])} chunk(s)."
                )

            # Stage 6: Upsert into the existing persistent ChromaDB collection.
            if collection is None:
                client = get_chroma_client(PROJECT_ROOT / DEFAULT_PERSIST_DIRECTORY)
                collection = get_or_create_collection(client, DEFAULT_COLLECTION_NAME, "cosine")

            store_stats = add_embeddings_to_collection(
                records=embedded,
                collection=collection,
                expected_dimension=emb_cfg.expected_dimension,
            )
            if store_stats.get("failed_records"):
                raise RuntimeError(
                    f"ChromaDB upsert failed for {len(store_stats['failed_records'])} record(s)."
                )

            doc_record.chroma_document_id = chroma_doc_id
            doc_record.page_count = len(extracted_pages)
            doc_record.chunk_count = len(embedded)
            doc_record.processing_status = "completed"
            doc_record.processed_at = _utcnow()
            db.commit()
            db.refresh(doc_record)
            return doc_record

    except Exception as exc:
        logger.exception("PDF ingestion failed for document %s: %s", doc_record.id, exc)
        # Clean up any partial chunks inserted into ChromaDB for this document.
        if collection is not None:
            try:
                collection.delete(where={"document_id": chroma_doc_id})
            except Exception:
                pass
        doc_record.processing_status = "failed"
        doc_record.processing_error = str(exc)[:1000]
        db.commit()
        db.refresh(doc_record)
        return doc_record


def delete_document_from_chroma(
    chroma_document_id: str | None,
    *,
    collection: Any | None = None,
) -> None:
    """Delete only the chunks belonging to ``chroma_document_id`` from ChromaDB."""
    if not chroma_document_id:
        return
    if collection is None:
        client = get_chroma_client(PROJECT_ROOT / DEFAULT_PERSIST_DIRECTORY)
        collection = get_or_create_collection(client, DEFAULT_COLLECTION_NAME, "cosine")
    collection.delete(where={"document_id": chroma_document_id})
    logger.info("Deleted ChromaDB chunks for document_id=%s", chroma_document_id)
