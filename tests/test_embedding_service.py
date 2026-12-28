"""Unit tests for Stage 5 Gemini Embeddings API service (mocked google-genai client)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.embedding_service import (  # noqa: E402
    DEFAULT_MODEL_NAME,
    EmbeddingConfig,
    clear_embedding_client_cache,
    embed_chunks,
    generate_embedding,
    generate_embedding_report,
    generate_embeddings,
    initialize_embedding_client,
    load_chunks_jsonl,
    load_existing_embeddings_map,
    save_embeddings,
    save_model_info,
    validate_embedding,
)
from backend.app.services.query_embedding import (  # noqa: E402
    QueryEmbeddingConfig,
    generate_query_embedding,
)


def _make_response(vectors: list[list[float]]) -> SimpleNamespace:
    return SimpleNamespace(
        embeddings=[SimpleNamespace(values=vec) for vec in vectors]
    )


class _DummyModels:
    """Mock matching google.genai.Client().models.embed_content API."""

    def __init__(self, dim: int = 4, fail_times: int = 0, fail_message: str = "429 rate limit") -> None:
        self.dim = dim
        self.fail_times = fail_times
        self.fail_message = fail_message
        self.calls: list[dict] = []

    def embed_content(self, model: str, contents: list[str], config=None):
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError(self.fail_message)
        vectors = [
            [round(((len(text) + idx) % 10 + 1) * 0.1 + i * 0.01, 6) for i in range(self.dim)]
            for idx, text in enumerate(contents)
        ]
        return _make_response(vectors)


class _DummyClient:
    def __init__(self, dim: int = 4, fail_times: int = 0, fail_message: str = "429 rate limit") -> None:
        self.models = _DummyModels(dim=dim, fail_times=fail_times, fail_message=fail_message)


def test_initialize_embedding_client_requires_api_key() -> None:
    clear_embedding_client_cache()
    cfg = EmbeddingConfig(api_key=None)
    with pytest.raises(ValueError, match="GEMINI_API_KEY is missing"):
        initialize_embedding_client(cfg)


def test_initialize_embedding_client_uses_google_genai() -> None:
    dummy = _DummyClient()
    cfg = EmbeddingConfig(api_key="test-fake-key", model_name=DEFAULT_MODEL_NAME)
    with patch("google.genai.Client", return_value=dummy) as mock_cls:
        client, returned_cfg = initialize_embedding_client(cfg)
        mock_cls.assert_called_once_with(api_key="test-fake-key")
        assert client is dummy
        assert returned_cfg.model_name == DEFAULT_MODEL_NAME


def test_generate_single_and_batch_embeddings_with_normalization() -> None:
    client = _DummyClient(dim=4)
    cfg = EmbeddingConfig(api_key="test-key", embedding_dimension=4, batch_size=2, normalize_embeddings=True)

    single = generate_embedding("Amount: ₹1,00,000 at 3.49%", client=client, config=cfg)
    assert len(single) == 4
    assert all(isinstance(v, float) for v in single)
    assert math.isclose(math.sqrt(sum(v * v for v in single)), 1.0, rel_tol=1e-6)

    batch = generate_embeddings(["First chunk", "Second chunk", "Third chunk"], client=client, config=cfg)
    assert len(batch) == 3
    assert all(len(vec) == 4 for vec in batch)
    # 1 single call + 2 sub-batches (size 2 and size 1)
    assert len(client.models.calls) == 3


def test_generate_embedding_rejects_empty_input() -> None:
    client = _DummyClient(dim=4)
    cfg = EmbeddingConfig(api_key="test-key", embedding_dimension=4)
    with pytest.raises(ValueError, match="empty"):
        generate_embedding("   ", client=client, config=cfg)


def test_retry_behavior_succeeds_on_transient_rate_limit() -> None:
    client = _DummyClient(dim=4, fail_times=2, fail_message="429 RESOURCE_EXHAUSTED")
    cfg = EmbeddingConfig(
        api_key="test-key",
        embedding_dimension=4,
        max_retries=3,
        retry_base_seconds=0.001,
    )
    vec = generate_embedding("FD interest rate?", client=client, config=cfg)
    assert len(vec) == 4
    assert len(client.models.calls) == 3


def test_retry_exhaustion_raises_sanitized_runtime_error() -> None:
    client = _DummyClient(dim=4, fail_times=5, fail_message="429 quota exceeded for test-secret-key")
    cfg = EmbeddingConfig(
        api_key="test-secret-key",
        embedding_dimension=4,
        max_retries=2,
        retry_base_seconds=0.001,
    )
    with pytest.raises(RuntimeError, match="rate limit or quota exceeded") as exc_info:
        generate_embedding("Loan foreclosure?", client=client, config=cfg)
    assert "test-secret-key" not in str(exc_info.value)


def test_parse_retry_delay_honors_server_hint() -> None:
    from backend.app.services.embedding_service import _extract_retry_delay_seconds

    exc = RuntimeError("429 RESOURCE_EXHAUSTED. Please retry in 12.5s.")
    assert _extract_retry_delay_seconds(exc, fallback=1.5) == pytest.approx(13.5)
    assert _extract_retry_delay_seconds(RuntimeError("generic 429"), fallback=2.0) == 2.0


def test_validate_embedding_rejects_nan_inf_and_non_numeric() -> None:
    assert validate_embedding([0.1, -0.2, 0.3], expected_dimension=3) == [0.1, -0.2, 0.3]

    with pytest.raises(ValueError, match="non-finite"):
        validate_embedding([0.1, float("nan"), 0.3])

    with pytest.raises(ValueError, match="non-finite"):
        validate_embedding([0.1, float("inf"), 0.3])

    with pytest.raises(ValueError, match="non-numeric"):
        validate_embedding([0.1, "bad", 0.3])

    with pytest.raises(ValueError, match="dimension mismatch"):
        validate_embedding([0.1, 0.2], expected_dimension=4)


def test_embed_chunks_preserves_ids_text_metadata_and_handles_invalid() -> None:
    client = _DummyClient(dim=4)
    chunks = [
        {
            "chunk_id": "sample_1_c0000_aaa",
            "text": "Deposit ₹1,00,000 at 3.49% with 18% GST and T+2 business days.",
            "metadata": {
                "source": "sample_1.pdf",
                "category": "fixed_deposits_wealth",
                "page": 1,
                "chunk_index": 0,
            },
        },
        {
            "chunk_id": "",
            "text": "Missing ID chunk",
            "metadata": {"source": "bad.pdf", "category": "bad", "page": 1},
        },
    ]
    cfg = EmbeddingConfig(api_key="test-key", embedding_dimension=4, batch_size=2)
    embedded, stats = embed_chunks(chunks, client=client, configuration=cfg)

    assert len(embedded) == 1
    rec = embedded[0]
    assert rec["chunk_id"] == "sample_1_c0000_aaa"
    assert rec["text"] == chunks[0]["text"]
    assert rec["metadata"] == chunks[0]["metadata"]
    assert len(rec["embedding"]) == 4
    assert stats["embedding_dimension"] == 4
    assert len(stats["failed_chunks"]) == 1


def test_embed_chunks_restartable_reuses_valid_existing_records() -> None:
    client = _DummyClient(dim=4)
    chunk_text = "Exact policy text ₹50,000"
    chunks = [
        {
            "chunk_id": "c1",
            "text": chunk_text,
            "metadata": {"source": "sample_1.pdf", "category": "cat", "page": 1},
        },
        {
            "chunk_id": "c2",
            "text": "Second policy text",
            "metadata": {"source": "sample_2.pdf", "category": "cat", "page": 2},
        },
    ]
    existing = {
        "c1": {
            "chunk_id": "c1",
            "text": chunk_text,
            "metadata": {"source": "sample_1.pdf", "category": "cat", "page": 1},
            "embedding": [0.5, 0.5, 0.5, 0.5],
        }
    }
    cfg = EmbeddingConfig(api_key="test-key", embedding_dimension=4, batch_size=2)
    embedded, stats = embed_chunks(chunks, client=client, configuration=cfg, existing_records=existing)

    assert len(embedded) == 2
    assert stats["reused_chunk_count"] == 1
    assert stats["newly_embedded_chunk_count"] == 1
    assert embedded[0]["embedding"] == [0.5, 0.5, 0.5, 0.5]
    # Only c2 should have been sent to Gemini API
    assert client.models.calls[0]["contents"] == ["Second policy text"]


def test_query_embedding_consistency_with_document_dimension() -> None:
    client = _DummyClient(dim=4)
    q_cfg = QueryEmbeddingConfig(
        model_name=DEFAULT_MODEL_NAME,
        expected_dimension=4,
        normalize_embeddings=True,
        task_type="RETRIEVAL_QUERY",
    )
    vec = generate_query_embedding("What is the FD rate?", model=client, config=q_cfg)
    assert len(vec) == 4
    assert client.models.calls[0]["config"].task_type == "RETRIEVAL_QUERY"
    assert client.models.calls[0]["config"].output_dimensionality == 4


def test_empty_input_and_missing_file_handling(tmp_path: Path) -> None:
    embedded, stats = embed_chunks([], client=_DummyClient())
    assert embedded == []
    assert stats["embedded_chunk_count"] == 0

    with pytest.raises(FileNotFoundError):
        load_chunks_jsonl(tmp_path / "missing_chunks.jsonl")


def test_save_jsonl_report_and_model_info(tmp_path: Path) -> None:
    client = _DummyClient(dim=4)
    chunks = [
        {
            "chunk_id": "sample_1_c0000_111",
            "text": "Synthetic text preserving ₹50,000 and 7.5%.",
            "metadata": {"source": "sample_1.pdf", "category": "cat_a", "page": 1},
        }
    ]
    cfg = EmbeddingConfig(api_key="test-key", embedding_dimension=4, batch_size=32, output_dir=str(tmp_path))
    embedded, stats = embed_chunks(chunks, client=client, configuration=cfg)

    jsonl_path = tmp_path / "embeddings.jsonl"
    report_path = tmp_path / "embedding_report.json"
    info_path = tmp_path / "model_info.json"

    save_embeddings(embedded, jsonl_path)
    report = generate_embedding_report(embedded, report_path, stats)
    info = save_model_info(info_path, cfg, embedding_dimension=4)

    raw = jsonl_path.read_text(encoding="utf-8")
    assert "₹50,000" in raw
    parsed = json.loads(raw.strip())
    assert isinstance(parsed["embedding"], list)
    assert all(isinstance(x, (int, float)) for x in parsed["embedding"])

    loaded_map = load_existing_embeddings_map(jsonl_path)
    assert "sample_1_c0000_111" in loaded_map

    assert report["successfully_embedded_chunks"] == 1
    assert report["embedding_dimension"] == 4
    assert report["provider"] == "google-genai"
    assert info["provider_library"] == "google-genai"
    assert info["model_name"] == cfg.model_name
    assert info["intended_distance_metric"] == "cosine"
    assert info_path.exists()
