"""Query embedding generation service using Gemini Embeddings API (Stage 7)."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .embedding_service import (
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_MODEL_NAME,
    DEFAULT_NORMALIZE_EMBEDDINGS,
    DEFAULT_QUERY_TASK_TYPE,
    EmbeddingConfig,
    clear_embedding_client_cache,
    generate_embedding,
    get_embedding_client,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_MODEL_INFO_PATH = PROJECT_ROOT / "backend" / "embeddings" / "model_info.json"
DEFAULT_MAX_QUERY_LENGTH = 1000


class QueryEmbeddingConfig(BaseModel):
    """Runtime settings for query embedding generation aligned with Stage 5."""

    model_name: str = Field(default=DEFAULT_MODEL_NAME)
    normalize_embeddings: bool = Field(default=DEFAULT_NORMALIZE_EMBEDDINGS)
    expected_dimension: int = Field(default=DEFAULT_EMBEDDING_DIMENSION, gt=0)
    task_type: str = Field(default=DEFAULT_QUERY_TASK_TYPE)
    max_query_length: int = Field(default=DEFAULT_MAX_QUERY_LENGTH, gt=0)


def load_query_embedding_config(
    model_info_path: Path | str = DEFAULT_MODEL_INFO_PATH,
) -> QueryEmbeddingConfig:
    """Load query embedding settings from Stage 5 ``model_info.json``."""
    path = Path(model_info_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(
            f"Stage 5 model_info.json not found at {path}. "
            "Run Stage 5 (generate_embeddings.py) first."
        )

    info = json.loads(path.read_text(encoding="utf-8"))
    return QueryEmbeddingConfig(
        model_name=info.get("model_name", DEFAULT_MODEL_NAME),
        normalize_embeddings=bool(
            info.get("normalize_embeddings", DEFAULT_NORMALIZE_EMBEDDINGS)
        ),
        expected_dimension=int(info["embedding_dimension"]),
        task_type=info.get("query_task_type", DEFAULT_QUERY_TASK_TYPE),
    )


def validate_query(
    query: Any,
    max_length: int = DEFAULT_MAX_QUERY_LENGTH,
) -> str:
    """Validate and trim a customer query string (treated purely as data)."""
    if not isinstance(query, str):
        raise ValueError("Query must be a string.")
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Query cannot be empty or whitespace-only.")
    if len(cleaned) > max_length:
        raise ValueError(
            f"Query length ({len(cleaned)}) exceeds maximum allowed ({max_length})."
        )
    return cleaned


def validate_query_embedding(
    embedding: Any,
    expected_dimension: int | None = None,
) -> list[float]:
    """Validate that a query embedding contains finite numeric values of expected size."""
    if hasattr(embedding, "tolist"):
        embedding = embedding.tolist()
    if not isinstance(embedding, (list, tuple)) or len(embedding) == 0:
        raise ValueError("Query embedding must be a non-empty numeric sequence.")

    vector: list[float] = []
    for idx, val in enumerate(embedding):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(
                f"Query embedding contains non-numeric value at index {idx}."
            )
        fval = float(val)
        if math.isnan(fval) or math.isinf(fval):
            raise ValueError(
                f"Query embedding contains non-finite value ({fval}) at index {idx}."
            )
        vector.append(fval)

    if expected_dimension is not None and len(vector) != expected_dimension:
        raise ValueError(
            f"Query embedding dimension mismatch: expected {expected_dimension}, "
            f"got {len(vector)}."
        )
    return vector


def clear_model_cache() -> None:
    """Clear cached Gemini API embedding clients (useful in tests)."""
    clear_embedding_client_cache()


def generate_query_embedding(
    query: str,
    model: Any | None = None,
    config: QueryEmbeddingConfig | None = None,
) -> list[float]:
    """Validate ``query`` and return its normalized Gemini query embedding vector.

    ``model`` is kept as an optional injection point for unit tests (expects a
    google-genai client or fake client exposing ``models.embed_content``).
    """
    cfg = config or load_query_embedding_config()
    validated_query = validate_query(query, max_length=cfg.max_query_length)

    env_cfg = EmbeddingConfig.from_env()
    emb_cfg = EmbeddingConfig(
        api_key=env_cfg.api_key,
        model_name=cfg.model_name,
        embedding_dimension=cfg.expected_dimension,
        normalize_embeddings=cfg.normalize_embeddings,
        max_retries=env_cfg.max_retries,
        retry_base_seconds=env_cfg.retry_base_seconds,
        timeout_seconds=env_cfg.timeout_seconds,
        query_task_type=cfg.task_type,
    )

    if model is not None:
        # Backwards-compatible hook for tests that pass a mock object with .encode()
        if hasattr(model, "encode") and not hasattr(model, "models"):
            raw = model.encode(
                validated_query,
                normalize_embeddings=cfg.normalize_embeddings,
                convert_to_numpy=True,
            )
            return validate_query_embedding(raw, expected_dimension=cfg.expected_dimension)
        active_client = model
    else:
        active_client, emb_cfg = get_embedding_client(emb_cfg)

    vector = generate_embedding(
        validated_query,
        client=active_client,
        config=emb_cfg,
        task_type=cfg.task_type,
        normalize_embeddings=cfg.normalize_embeddings,
    )
    return validate_query_embedding(vector, expected_dimension=cfg.expected_dimension)
