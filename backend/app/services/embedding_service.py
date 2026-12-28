"""Gemini Embeddings API service using the google-genai SDK (Stage 5).

Replaces local Sentence Transformers / PyTorch embeddings so the backend runs
without loading heavy ML models into RAM (ideal for Render Free 512 MB RAM).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Load backend/.env safely if present (never log secret values).
_BACKEND_ENV = Path(__file__).resolve().parent.parent.parent / ".env"
if _BACKEND_ENV.exists():
    load_dotenv(dotenv_path=_BACKEND_ENV, override=False)

DEFAULT_MODEL_NAME = "gemini-embedding-001"
DEFAULT_EMBEDDING_DIMENSION = 768
DEFAULT_BATCH_SIZE = 50
DEFAULT_NORMALIZE_EMBEDDINGS = True
DEFAULT_MAX_RETRIES = 4
DEFAULT_RETRY_BASE_SECONDS = 1.5
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_DOCUMENT_TASK_TYPE = "RETRIEVAL_DOCUMENT"
DEFAULT_QUERY_TASK_TYPE = "RETRIEVAL_QUERY"
REQUIRED_METADATA_FIELDS = ("source", "category", "page")

# Reusable Gemini API client keyed by masked configuration (never stores raw key in logs).
_CLIENT_CACHE: dict[str, Any] = {}


def _is_retryable_error(exc: Exception) -> bool:
    """Return True for transient network, timeout, rate-limit, or 5xx errors."""
    msg = str(exc).lower()
    retry_markers = (
        "429",
        "rate limit",
        "quota",
        "resource exhausted",
        "resource_exhausted",
        "timeout",
        "timed out",
        "deadline",
        "temporarily unavailable",
        "500",
        "502",
        "503",
        "504",
        "unavailable",
        "internal",
        "connection reset",
        "connection aborted",
    )
    return any(marker in msg for marker in retry_markers)


def _sanitize_error_message(exc: Exception, api_key: str | None = None) -> str:
    """Sanitize exception text so secrets/API keys are never leaked."""
    text = str(exc)
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    lower = text.lower()
    if "api key" in lower or "unauthorized" in lower or "401" in lower:
        return "Gemini Embeddings authentication failed. Verify GEMINI_API_KEY in backend/.env."
    if "429" in lower or "rate limit" in lower or "quota" in lower or "resource_exhausted" in lower:
        return f"Gemini Embeddings rate limit or quota exceeded: {text[:240]}"
    return text[:400]


def _l2_normalize(vector: list[float]) -> list[float]:
    """L2-normalize a vector so cosine similarity matches dot product."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        raise ValueError("Cannot normalize a zero-magnitude embedding vector.")
    return [v / norm for v in vector]


class EmbeddingConfig(BaseModel):
    """Configurable parameters for Gemini document and query embeddings."""

    api_key: str | None = Field(default=None, repr=False)
    model_name: str = Field(default=DEFAULT_MODEL_NAME)
    embedding_dimension: int = Field(default=DEFAULT_EMBEDDING_DIMENSION, gt=0)
    batch_size: int = Field(default=DEFAULT_BATCH_SIZE, gt=0)
    normalize_embeddings: bool = Field(default=DEFAULT_NORMALIZE_EMBEDDINGS)
    max_retries: int = Field(default=DEFAULT_MAX_RETRIES, ge=0)
    retry_base_seconds: float = Field(default=DEFAULT_RETRY_BASE_SECONDS, gt=0)
    timeout_seconds: float = Field(default=DEFAULT_TIMEOUT_SECONDS, gt=0)
    document_task_type: str = Field(default=DEFAULT_DOCUMENT_TASK_TYPE)
    query_task_type: str = Field(default=DEFAULT_QUERY_TASK_TYPE)
    output_dir: str = Field(default="backend/embeddings")

    @classmethod
    def from_env(cls, output_dir: str = "backend/embeddings") -> "EmbeddingConfig":
        raw_key = os.getenv("GEMINI_API_KEY", "").strip()
        api_key = raw_key if raw_key and raw_key != "your_api_key_here" else None
        model_name = (
            os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_MODEL_NAME).strip()
            or DEFAULT_MODEL_NAME
        )
        raw_dim = os.getenv("GEMINI_EMBEDDING_DIM", str(DEFAULT_EMBEDDING_DIMENSION)).strip()
        raw_batch = os.getenv("GEMINI_EMBEDDING_BATCH_SIZE", str(DEFAULT_BATCH_SIZE)).strip()
        raw_retries = os.getenv("GEMINI_EMBEDDING_MAX_RETRIES", str(DEFAULT_MAX_RETRIES)).strip()
        raw_backoff = os.getenv(
            "GEMINI_EMBEDDING_RETRY_BASE_SECONDS", str(DEFAULT_RETRY_BASE_SECONDS)
        ).strip()
        raw_timeout = os.getenv(
            "GEMINI_EMBEDDING_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)
        ).strip()
        raw_norm = os.getenv("GEMINI_EMBEDDING_NORMALIZE", "true").strip().lower()
        return cls(
            api_key=api_key,
            model_name=model_name,
            embedding_dimension=int(raw_dim),
            batch_size=int(raw_batch),
            normalize_embeddings=raw_norm not in ("0", "false", "no"),
            max_retries=int(raw_retries),
            retry_base_seconds=float(raw_backoff),
            timeout_seconds=float(raw_timeout),
            output_dir=output_dir,
        )


def initialize_embedding_client(config: EmbeddingConfig | None = None) -> tuple[Any, EmbeddingConfig]:
    """Initialize (or raise a clear error for) the google-genai client."""
    cfg = config or EmbeddingConfig.from_env()
    if not cfg.api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing or still set to a placeholder. "
            "Configure GEMINI_API_KEY in backend/.env or environment variables."
        )

    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "google-genai SDK is not installed. Run: pip install google-genai"
        ) from exc

    client = genai.Client(api_key=cfg.api_key)
    logger.info("Initialized Gemini Embeddings client for model '%s'.", cfg.model_name)
    return client, cfg


def get_embedding_client(config: EmbeddingConfig | None = None) -> tuple[Any, EmbeddingConfig]:
    """Return a cached reusable google-genai client for the current process."""
    cfg = config or EmbeddingConfig.from_env()
    if not cfg.api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing or still set to a placeholder. "
            "Configure GEMINI_API_KEY in backend/.env or environment variables."
        )
    cache_key = f"{hash(cfg.api_key)}:{cfg.model_name}"
    if cache_key not in _CLIENT_CACHE:
        client, _ = initialize_embedding_client(cfg)
        _CLIENT_CACHE[cache_key] = client
    return _CLIENT_CACHE[cache_key], cfg


def clear_embedding_client_cache() -> None:
    """Clear cached Gemini API clients (useful in tests)."""
    _CLIENT_CACHE.clear()


def _to_float_list(raw_vector: Any) -> list[float]:
    """Convert a sequence or numpy-like array into a plain list of Python floats."""
    if hasattr(raw_vector, "tolist"):
        raw_vector = raw_vector.tolist()
    if not isinstance(raw_vector, (list, tuple)):
        raise ValueError(f"Expected vector sequence, got {type(raw_vector).__name__}.")
    result: list[float] = []
    for value in raw_vector:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"Embedding contains non-numeric value: {value!r} ({type(value).__name__})."
            )
        result.append(float(value))
    return result


def validate_embedding(
    embedding: Any,
    expected_dimension: int | None = None,
) -> list[float]:
    """Validate that an embedding is a non-empty list of finite numeric values."""
    vector = _to_float_list(embedding)
    if not vector:
        raise ValueError("Embedding vector is empty.")

    if expected_dimension is not None and len(vector) != expected_dimension:
        raise ValueError(
            f"Embedding dimension mismatch: expected {expected_dimension}, got {len(vector)}."
        )

    for idx, value in enumerate(vector):
        if math.isnan(value) or math.isinf(value):
            raise ValueError(
                f"Embedding contains non-finite value ({value}) at index {idx}."
            )

    return vector


def _extract_vectors_from_response(response: Any, expected_count: int) -> list[list[float]]:
    """Extract raw float vectors from a google-genai embed_content response."""
    if response is None:
        raise ValueError("Gemini Embeddings API returned an empty response object.")

    embeddings = getattr(response, "embeddings", None)
    if embeddings is None and isinstance(response, dict):
        embeddings = response.get("embeddings")

    if not embeddings:
        raise ValueError("Gemini Embeddings API response contained no embeddings.")

    vectors: list[list[float]] = []
    for item in embeddings:
        values = getattr(item, "values", None)
        if values is None and isinstance(item, dict):
            values = item.get("values")
        if values is None:
            raise ValueError("Embedding item in Gemini response is missing 'values'.")
        vectors.append(_to_float_list(values))

    if len(vectors) != expected_count:
        raise ValueError(
            f"Gemini API returned {len(vectors)} embedding(s) for {expected_count} input text(s)."
        )
    return vectors


_RETRY_DELAY_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


def _extract_retry_delay_seconds(exc: Exception, fallback: float) -> float:
    """Honor server-suggested retryDelay (e.g. 'Please retry in 53.9s.') when present."""
    match = _RETRY_DELAY_RE.search(str(exc))
    if match:
        return min(max(float(match.group(1)) + 1.0, fallback), 120.0)
    return fallback


def _call_embed_content_with_retry(
    client: Any,
    contents: list[str],
    config: EmbeddingConfig,
    task_type: str,
) -> list[list[float]]:
    """Call ``client.models.embed_content`` with bounded exponential backoff retries."""
    from google.genai import types

    embed_cfg = types.EmbedContentConfig(
        task_type=task_type,
        output_dimensionality=config.embedding_dimension,
    )

    last_error: Exception | None = None
    attempts = config.max_retries + 1
    for attempt in range(1, attempts + 1):
        try:
            response = client.models.embed_content(
                model=config.model_name,
                contents=contents,
                config=embed_cfg,
            )
            return _extract_vectors_from_response(response, expected_count=len(contents))
        except Exception as exc:
            last_error = exc
            retryable = _is_retryable_error(exc)
            if not retryable or attempt >= attempts:
                safe_msg = _sanitize_error_message(exc, config.api_key)
                raise RuntimeError(safe_msg) from exc

            base_delay = config.retry_base_seconds * (2 ** (attempt - 1))
            delay = _extract_retry_delay_seconds(exc, base_delay)
            logger.warning(
                "Transient Gemini embedding error (attempt %d/%d): %s. Retrying in %.1fs...",
                attempt,
                attempts,
                _sanitize_error_message(exc, config.api_key),
                delay,
            )
            time.sleep(delay)

    safe_msg = _sanitize_error_message(last_error or RuntimeError("Unknown error"), config.api_key)
    raise RuntimeError(safe_msg)


def generate_embedding(
    text: str,
    client: Any | None = None,
    config: EmbeddingConfig | None = None,
    *,
    task_type: str | None = None,
    normalize_embeddings: bool | None = None,
) -> list[float]:
    """Generate and validate a single Gemini embedding vector without modifying ``text``."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Cannot generate embedding for empty or non-string text.")

    cfg = config or EmbeddingConfig.from_env()
    active_client = client if client is not None else get_embedding_client(cfg)[0]
    active_task = task_type or cfg.document_task_type
    do_normalize = cfg.normalize_embeddings if normalize_embeddings is None else normalize_embeddings

    vectors = _call_embed_content_with_retry(
        client=active_client,
        contents=[text],
        config=cfg,
        task_type=active_task,
    )
    vec = validate_embedding(vectors[0], expected_dimension=cfg.embedding_dimension)
    return _l2_normalize(vec) if do_normalize else vec


def generate_embeddings(
    texts: list[str],
    client: Any | None = None,
    config: EmbeddingConfig | None = None,
    *,
    batch_size: int | None = None,
    task_type: str | None = None,
    normalize_embeddings: bool | None = None,
) -> list[list[float]]:
    """Generate and validate Gemini embeddings for a batch of texts in order."""
    if not texts:
        return []

    cfg = config or EmbeddingConfig.from_env()
    effective_batch = batch_size if batch_size is not None else cfg.batch_size
    if effective_batch <= 0:
        raise ValueError("batch_size must be a positive integer.")

    for idx, item in enumerate(texts):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Cannot generate embedding for empty or non-string text at index {idx}.")

    active_client = client if client is not None else get_embedding_client(cfg)[0]
    active_task = task_type or cfg.document_task_type
    do_normalize = cfg.normalize_embeddings if normalize_embeddings is None else normalize_embeddings

    all_vectors: list[list[float]] = []
    for start in range(0, len(texts), effective_batch):
        sub_batch = texts[start : start + effective_batch]
        raw_vectors = _call_embed_content_with_retry(
            client=active_client,
            contents=sub_batch,
            config=cfg,
            task_type=active_task,
        )
        for raw_vec in raw_vectors:
            clean_vec = validate_embedding(raw_vec, expected_dimension=cfg.embedding_dimension)
            all_vectors.append(_l2_normalize(clean_vec) if do_normalize else clean_vec)

    if len(all_vectors) != len(texts):
        raise ValueError(
            f"Expected {len(texts)} embeddings, received {len(all_vectors)}."
        )
    return all_vectors


def _validate_chunk_record(record: Any, index: int) -> tuple[str, str, dict[str, Any], list[str]]:
    """Validate one Stage 4 chunk record and return (chunk_id, text, metadata, warnings)."""
    if not isinstance(record, dict):
        raise ValueError(f"Chunk record #{index} must be a JSON object.")

    chunk_id = record.get("chunk_id")
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ValueError(f"Chunk record #{index} is missing a valid 'chunk_id'.")

    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Chunk '{chunk_id}' has missing or empty 'text'.")

    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"Chunk '{chunk_id}' is missing a valid 'metadata' dict.")

    warnings: list[str] = []
    missing = [key for key in REQUIRED_METADATA_FIELDS if key not in metadata]
    if missing:
        warnings.append(
            f"Chunk '{chunk_id}' is missing recommended metadata field(s): {missing}"
        )

    return chunk_id, text, metadata, warnings


def embed_chunks(
    chunks: list[dict[str, Any]],
    client: Any | None = None,
    configuration: EmbeddingConfig | None = None,
    *,
    existing_records: dict[str, dict[str, Any]] | None = None,
    progress_callback: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Embed valid Stage 4 chunks in batches via Gemini API.

    Supports restartability via ``existing_records`` (mapping chunk_id -> record)
    so already-embedded valid chunks are reused without re-calling the API.
    """
    cfg = configuration or EmbeddingConfig.from_env()
    start_time = time.perf_counter()

    valid_items: list[tuple[str, str, dict[str, Any]]] = []
    failed_chunks: list[dict[str, Any]] = []
    metadata_warnings: list[str] = []
    invalid_vector_count = 0
    reused_count = 0

    for idx, record in enumerate(chunks, start=1):
        try:
            chunk_id, text, metadata, warnings = _validate_chunk_record(record, idx)
            metadata_warnings.extend(warnings)
            valid_items.append((chunk_id, text, metadata))
        except ValueError as exc:
            cid = record.get("chunk_id") if isinstance(record, dict) else None
            logger.error("Skipping invalid chunk #%d (%s): %s", idx, cid, exc)
            failed_chunks.append(
                {
                    "chunk_id": cid,
                    "record_index": idx,
                    "error_type": "invalid_chunk",
                    "message": str(exc),
                }
            )

    embedded_by_id: dict[str, dict[str, Any]] = {}
    pending_items: list[tuple[str, str, dict[str, Any]]] = []

    for chunk_id, text, metadata in valid_items:
        existing = existing_records.get(chunk_id) if existing_records else None
        if existing is not None:
            try:
                existing_vec = validate_embedding(
                    existing.get("embedding"),
                    expected_dimension=cfg.embedding_dimension,
                )
                if existing.get("text") == text:
                    embedded_by_id[chunk_id] = {
                        "chunk_id": chunk_id,
                        "text": text,
                        "metadata": metadata,
                        "embedding": existing_vec,
                    }
                    reused_count += 1
                    continue
            except ValueError:
                pass
        pending_items.append((chunk_id, text, metadata))

    active_client = client
    if pending_items and active_client is None:
        active_client, _ = get_embedding_client(cfg)

    for batch_start in range(0, len(pending_items), cfg.batch_size):
        batch = pending_items[batch_start : batch_start + cfg.batch_size]
        batch_texts = [item[1] for item in batch]

        try:
            batch_vectors = generate_embeddings(
                batch_texts,
                client=active_client,
                config=cfg,
                batch_size=len(batch_texts),
                task_type=cfg.document_task_type,
                normalize_embeddings=cfg.normalize_embeddings,
            )
            for (chunk_id, text, metadata), vec in zip(batch, batch_vectors):
                embedded_by_id[chunk_id] = {
                    "chunk_id": chunk_id,
                    "text": text,
                    "metadata": metadata,
                    "embedding": vec,
                }
            if progress_callback:
                progress_callback(batch_start + len(batch), len(pending_items), embedded_by_id)
        except Exception as exc:
            logger.error(
                "Batch embedding failed for items %d..%d: %s; retrying per-chunk.",
                batch_start + 1,
                batch_start + len(batch),
                _sanitize_error_message(exc, cfg.api_key),
            )
            for chunk_id, text, metadata in batch:
                try:
                    vec = generate_embedding(
                        text,
                        client=active_client,
                        config=cfg,
                        task_type=cfg.document_task_type,
                        normalize_embeddings=cfg.normalize_embeddings,
                    )
                    embedded_by_id[chunk_id] = {
                        "chunk_id": chunk_id,
                        "text": text,
                        "metadata": metadata,
                        "embedding": vec,
                    }
                except Exception as item_exc:
                    msg = _sanitize_error_message(item_exc, cfg.api_key)
                    if "non-finite" in msg.lower() or "non-numeric" in msg.lower() or "dimension" in msg.lower():
                        invalid_vector_count += 1
                    logger.error("Failed to embed chunk '%s': %s", chunk_id, msg)
                    failed_chunks.append(
                        {
                            "chunk_id": chunk_id,
                            "error_type": "embedding_error",
                            "message": msg,
                        }
                    )

    # Preserve exact input chunk order.
    embedded_records = [
        embedded_by_id[chunk_id]
        for chunk_id, _, _ in valid_items
        if chunk_id in embedded_by_id
    ]

    total_time = time.perf_counter() - start_time
    stats = {
        "input_chunk_count": len(chunks),
        "embedded_chunk_count": len(embedded_records),
        "reused_chunk_count": reused_count,
        "newly_embedded_chunk_count": len(embedded_records) - reused_count,
        "failed_chunks": failed_chunks,
        "invalid_vector_count": invalid_vector_count,
        "metadata_warnings": metadata_warnings,
        "embedding_dimension": cfg.embedding_dimension if embedded_records else 0,
        "total_processing_time_seconds": round(total_time, 4),
        "avg_time_per_chunk_seconds": (
            round(total_time / len(embedded_records), 6) if embedded_records else 0.0
        ),
        "config": cfg.model_dump(exclude={"api_key"}),
    }
    logger.info(
        "Embedded %d/%d chunk(s) (reused=%d, failed=%d, dim=%s) in %.2fs",
        len(embedded_records),
        len(chunks),
        reused_count,
        len(failed_chunks),
        stats["embedding_dimension"],
        total_time,
    )
    return embedded_records, stats


def load_chunks_jsonl(
    file_path: Path | str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load Stage 4 chunk records from UTF-8 JSONL."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Chunks JSONL file not found: {path}")

    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    content = path.read_text(encoding="utf-8")

    for line_number, line in enumerate(content.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            records.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            logger.error("Invalid JSON on line %d of %s: %s", line_number, path, exc)
            errors.append(
                {
                    "line_number": line_number,
                    "error_type": "invalid_jsonl",
                    "message": f"Invalid JSON on line {line_number}: {exc}",
                }
            )

    logger.info("Loaded %d chunk(s) from %s (%d parse error(s))", len(records), path, len(errors))
    return records, errors


def load_existing_embeddings_map(file_path: Path | str) -> dict[str, dict[str, Any]]:
    """Load existing embedding JSONL into a dict keyed by chunk_id for restartable runs."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        return {}
    mapping: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
            cid = rec.get("chunk_id")
            if isinstance(cid, str) and cid.strip():
                mapping[cid] = rec
        except json.JSONDecodeError:
            continue
    return mapping


def save_embeddings(records: list[dict[str, Any]], output_path: Path | str) -> Path:
    """Save embedding records to UTF-8 JSONL (arrays of numbers, exact text preserved)."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = out_file.with_suffix(out_file.suffix + ".tmp")
    with tmp_file.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp_file.replace(out_file)
    logger.info("Saved %d embedding record(s) to %s", len(records), out_file)
    return out_file


def generate_embedding_report(
    records: list[dict[str, Any]],
    report_path: Path | str,
    stats: dict[str, Any],
    load_errors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate and persist ``embedding_report.json``."""
    cfg = stats.get("config", EmbeddingConfig().model_dump(exclude={"api_key"}))
    per_doc: dict[str, int] = {}
    for rec in records:
        src = rec.get("metadata", {}).get("source", "unknown")
        per_doc[src] = per_doc.get(src, 0) + 1

    all_errors = (load_errors or []) + stats.get("failed_chunks", [])

    report: dict[str, Any] = {
        "total_input_chunks": stats.get("input_chunk_count", 0),
        "successfully_embedded_chunks": len(records),
        "reused_existing_chunks": stats.get("reused_chunk_count", 0),
        "newly_embedded_chunks": stats.get("newly_embedded_chunk_count", len(records)),
        "failed_chunk_count": len(stats.get("failed_chunks", [])),
        "source_documents_count": len(per_doc),
        "embeddings_per_document": per_doc,
        "provider": "google-genai",
        "model_name": cfg["model_name"],
        "embedding_dimension": stats.get("embedding_dimension", 0),
        "batch_size": cfg["batch_size"],
        "normalize_embeddings": cfg["normalize_embeddings"],
        "document_task_type": cfg.get("document_task_type", DEFAULT_DOCUMENT_TASK_TYPE),
        "query_task_type": cfg.get("query_task_type", DEFAULT_QUERY_TASK_TYPE),
        "avg_embedding_time_seconds": stats.get("avg_time_per_chunk_seconds", 0.0),
        "total_processing_time_seconds": stats.get("total_processing_time_seconds", 0.0),
        "invalid_or_non_finite_vectors": stats.get("invalid_vector_count", 0),
        "missing_metadata_warnings": stats.get("metadata_warnings", []),
        "errors_and_skipped": all_errors,
    }

    out_file = Path(report_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    logger.info("Saved embedding report to %s", out_file)
    return report


def save_model_info(
    output_path: Path | str,
    configuration: EmbeddingConfig,
    embedding_dimension: int,
) -> dict[str, Any]:
    """Generate and persist ``model_info.json`` describing Gemini embedding configuration."""
    genai_version = "unknown"
    try:
        from google import genai

        genai_version = getattr(genai, "__version__", "unknown")
    except ImportError:
        pass

    info: dict[str, Any] = {
        "model_name": configuration.model_name,
        "provider_library": "google-genai",
        "library_version": genai_version,
        "embedding_dimension": embedding_dimension,
        "intended_distance_metric": "cosine",
        "normalize_embeddings": configuration.normalize_embeddings,
        "document_task_type": configuration.document_task_type,
        "query_task_type": configuration.query_task_type,
        "batch_size": configuration.batch_size,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Generated using Google Gemini Embeddings API via google-genai SDK (no local PyTorch/SentenceTransformers).",
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2, ensure_ascii=False)
    logger.info("Saved model info to %s", out_file)
    return info
