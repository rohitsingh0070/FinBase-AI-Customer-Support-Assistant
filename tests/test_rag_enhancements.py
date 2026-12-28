"""Unit tests for BM25 hybrid search, query rewriter, TTL cache, and observability."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.hybrid_search import (  # noqa: E402
    BM25Index,
    reciprocal_rank_fusion,
    tokenize_for_bm25,
)
from backend.app.services.query_cache import (  # noqa: E402
    QueryCache,
    build_cache_key,
)
from backend.app.services.query_rewriter import (  # noqa: E402
    needs_query_rewrite,
    rewrite_follow_up_query,
)


def test_bm25_tokenizer_preserves_financial_terms() -> None:
    tokens = tokenize_for_bm25("Charge: ₹1,00,000 + 18% GST within T+2 days (Form 15G).")
    assert "₹1,00,000" in tokens
    assert "18%" in tokens
    assert "t+2" in tokens
    assert "15g" in tokens


def test_bm25_search_and_category_filter() -> None:
    records = [
        {
            "chunk_id": "c1",
            "text": "Personal loan foreclosure charge is 3% plus 18% GST before 24 months.",
            "metadata": {"source": "sample_5.pdf", "category": "personal_loans", "section": "Foreclosure"},
        },
        {
            "chunk_id": "c2",
            "text": "Fixed deposit senior citizen interest rate is 8.00% p.a. Form 15G exemption applies.",
            "metadata": {"source": "sample_1.pdf", "category": "fixed_deposits_wealth", "section": "FD TDS"},
        },
    ]
    idx = BM25Index().fit(records)
    hits = idx.search("18% GST foreclosure", top_k=5)
    assert hits[0]["chunk_id"] == "c1"

    filtered = idx.search("18% GST foreclosure", top_k=5, filters={"category": "fixed_deposits_wealth"})
    assert filtered == []


def test_rrf_boosts_matching_vector_hits_without_adding_oos_chunks() -> None:
    vector_hits = [
        {"chunk_id": "c1", "text": "a", "metadata": {}, "distance": 0.25},
        {"chunk_id": "c2", "text": "b", "metadata": {}, "distance": 0.27},
    ]
    bm25_hits = [
        {"chunk_id": "c2", "text": "b", "metadata": {}, "bm25_score": 5.0},
        {"chunk_id": "c_oos", "text": "unrelated", "metadata": {}, "bm25_score": 9.9},
    ]
    fused = reciprocal_rank_fusion(vector_hits, bm25_hits, top_k=5)
    ids = [h["chunk_id"] for h in fused]
    assert "c_oos" not in ids
    assert set(ids) == {"c1", "c2"}
    assert all("rrf_score" in h for h in fused)


def test_query_rewriter_skips_standalone_and_rewrites_follow_up() -> None:
    history = [
        {"role": "user", "content": "What is the 1-year fixed deposit interest rate?"},
        {"role": "assistant", "content": "The regular rate is 7.50% p.a."},
    ]
    assert needs_query_rewrite("What about senior citizens?", history) is True
    assert needs_query_rewrite("What are the credit card annual fees and cashback limits?", history) is False

    calls: list[str] = []

    def fake_llm(prompt: str, system_instruction: str | None = None):
        calls.append(prompt)
        return {"status": "success", "text": "What is the 1-year fixed deposit interest rate for senior citizens?"}

    rewritten, changed = rewrite_follow_up_query("What about senior citizens?", history, llm_fn=fake_llm)
    assert changed is True
    assert "senior citizens" in rewritten.lower()
    assert len(calls) == 1

    # Standalone skips LLM completely
    same, changed2 = rewrite_follow_up_query("What are the personal loan foreclosure charges?", history, llm_fn=fake_llm)
    assert changed2 is False
    assert same == "What are the personal loan foreclosure charges?"
    assert len(calls) == 1


def test_query_rewriter_falls_back_on_error() -> None:
    history = [{"role": "user", "content": "Tell me about FD"}]

    def failing_llm(prompt: str, system_instruction: str | None = None):
        return {"status": "llm_error", "message": "timeout"}

    out, changed = rewrite_follow_up_query("What about rates?", history, llm_fn=failing_llm)
    assert changed is False
    assert out == "What about rates?"


def test_query_cache_ttl_lru_and_key_normalization() -> None:
    k1 = build_cache_key("  What is FD rate? ", 5, {"category": "fd"})
    k2 = build_cache_key("what is fd rate?", 5, {"category": "fd"})
    k3 = build_cache_key("what is fd rate?", 5, {"category": "loans"})
    assert k1 == k2
    assert k1 != k3

    cache = QueryCache(max_entries=2, ttl_seconds=60.0)
    assert cache.get(k1) is None
    cache.set(k1, {"answer": "7.5%"})
    cache.set("other1", {"answer": "a"})
    assert cache.get(k1)["answer"] == "7.5%"
    cache.set("other2", {"answer": "b"})  # evicts LRU ("other1")
    assert cache.get("other1") is None
    assert cache.get(k1)["answer"] == "7.5%"
    assert cache.stats()["hit_rate"] > 0

    short_cache = QueryCache(max_entries=5, ttl_seconds=1.0)
    short_cache.set("k", {"answer": "tmp"})
    short_cache._store["k"] = (time.monotonic() - 1.0, {"answer": "tmp"})
    assert short_cache.get("k") is None


def test_observability_headers_attached() -> None:
    os.environ["ENVIRONMENT"] = "test"
    from backend.app.main import create_app

    client = TestClient(create_app())
    resp = client.get("/health")
    assert resp.status_code == 200
    assert "X-Request-ID" in resp.headers
    assert "X-Response-Time-Ms" in resp.headers
    assert float(resp.headers["X-Response-Time-Ms"]) >= 0.0
