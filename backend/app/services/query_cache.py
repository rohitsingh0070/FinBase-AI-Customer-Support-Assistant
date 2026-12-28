"""Thread-safe in-memory LRU + TTL cache for repeated grounded RAG responses.

Saves Gemini API quota and cost while cutting repeat query latency to ~0 ms.
Uses zero external infrastructure (ideal for Render Free 512 MB RAM).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from typing import Any


def _normalize_query_key(query: str) -> str:
    return re.sub(r"\s+", " ", query.strip().lower())


def build_cache_key(
    query: str,
    top_k: int,
    filters: dict[str, str] | None = None,
) -> str:
    """Create a deterministic cache key for a normalized query + retrieval params."""
    payload = {
        "q": _normalize_query_key(query),
        "k": int(top_k),
        "f": sorted((filters or {}).items()),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class QueryCache:
    """Bounded LRU cache with per-entry TTL expiration."""

    def __init__(self, max_entries: int = 200, ttl_seconds: float = 600.0) -> None:
        self.max_entries = max(1, max_entries)
        self.ttl_seconds = max(1.0, ttl_seconds)
        self._store: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return copy.deepcopy(value)

    def set(self, key: str, value: dict[str, Any]) -> None:
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            self._store[key] = (expires_at, copy.deepcopy(value))
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self.hits = 0
            self.misses = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "size": len(self._store),
                "max_entries": self.max_entries,
                "ttl_seconds": self.ttl_seconds,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
            }


_DEFAULT_CACHE = QueryCache()


def get_query_cache() -> QueryCache:
    """Return the process-wide shared query cache instance."""
    return _DEFAULT_CACHE
