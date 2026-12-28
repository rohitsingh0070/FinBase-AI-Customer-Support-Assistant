"""Pure-Python BM25 keyword search + Reciprocal Rank Fusion (RRF) for Hybrid Search.

Zero extra ML models or RAM overhead — ideal for Render Free (512 MB RAM).
Boosts recall on exact financial terms, percentages, codes, and policy labels
(e.g., '18% GST', 'Form 15G', 'T+2', '₹1,00,000') alongside vector similarity.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

# Preserve financial tokens like ₹1,00,000, 18%, T+2, 15G/15H, and policy codes.
_TOKEN_RE = re.compile(r"[a-z0-9₹]+(?:[.,+\-/][a-z0-9]+)*%?", re.IGNORECASE)

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "my", "of", "on", "or",
        "the", "this", "to", "what", "when", "where", "which", "who", "will", "with",
    }
)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize financial text while keeping numbers, currency, percentages, and codes."""
    if not text:
        return []
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(text)]
    return [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1 or any(ch.isdigit() for ch in tok)]


class BM25Index:
    """Lightweight Okapi BM25 index over chunk records."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: list[dict[str, Any]] = []
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 0.0

    @property
    def size(self) -> int:
        return len(self._docs)

    def fit(self, records: list[dict[str, Any]]) -> "BM25Index":
        """Build BM25 term frequencies and IDF table from chunk records."""
        self._docs = []
        self._doc_freqs = []
        self._doc_lens = []
        df: Counter[str] = Counter()

        for rec in records:
            text = str(rec.get("text") or "")
            cid = rec.get("chunk_id")
            if not cid or not text.strip():
                continue
            meta = rec.get("metadata") or {}
            # Lightly include section title in searchable text for policy-heading matches.
            section = str(meta.get("section") or "")
            tokens = tokenize_for_bm25(f"{section} {text}" if section else text)
            if not tokens:
                continue
            tf = Counter(tokens)
            self._docs.append({"chunk_id": cid, "text": text, "metadata": dict(meta)})
            self._doc_freqs.append(tf)
            self._doc_lens.append(len(tokens))
            for term in tf:
                df[term] += 1

        n_docs = len(self._docs)
        self._avgdl = (sum(self._doc_lens) / n_docs) if n_docs else 0.0
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        return self

    def search(
        self,
        query: str,
        top_k: int = 10,
        filters: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return top-k keyword matches sorted by descending BM25 score."""
        if not self._docs or top_k <= 0:
            return []
        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return []

        scored: list[tuple[float, int]] = []
        for idx, doc in enumerate(self._docs):
            if filters:
                meta = doc["metadata"]
                if any(str(meta.get(k, "")).lower() != str(v).lower() for k, v in filters.items()):
                    continue
            tf = self._doc_freqs[idx]
            dl = self._doc_lens[idx]
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl)) if self._avgdl else self.k1
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term)
                if not freq:
                    continue
                idf = self._idf.get(term, 0.0)
                score += idf * ((freq * (self.k1 + 1.0)) / (freq + denom_norm))
            if score > 0.0:
                scored.append((score, idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "chunk_id": self._docs[idx]["chunk_id"],
                "text": self._docs[idx]["text"],
                "metadata": self._docs[idx]["metadata"],
                "bm25_score": round(score, 6),
            }
            for score, idx in scored[:top_k]
        ]


def reciprocal_rank_fusion(
    vector_hits: list[dict[str, Any]],
    bm25_hits: list[dict[str, Any]],
    *,
    top_k: int = 5,
    rrf_k: int = 60,
    vector_weight: float = 0.7,
    bm25_weight: float = 0.3,
) -> list[dict[str, Any]]:
    """Fuse vector similarity and BM25 rankings using weighted RRF.

    Preserves exact vector ``distance`` and ``similarity_score`` for vector hits
    so downstream grounding & threshold safeguards remain strictly grounded.
    """
    fused: dict[str, dict[str, Any]] = {}
    scores: dict[str, float] = {}

    for rank, hit in enumerate(vector_hits, start=1):
        cid = hit["chunk_id"]
        fused[cid] = dict(hit)
        scores[cid] = scores.get(cid, 0.0) + vector_weight * (1.0 / (rrf_k + rank))

    for rank, hit in enumerate(bm25_hits, start=1):
        cid = hit["chunk_id"]
        if cid in fused:
            fused[cid]["bm25_score"] = hit.get("bm25_score")
            scores[cid] = scores.get(cid, 0.0) + bm25_weight * (1.0 / (rrf_k + rank))
        # Only boost chunks that already passed the vector relevance gate — never
        # let an out-of-scope keyword overlap override semantic abstention.

    ordered_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_k]
    results: list[dict[str, Any]] = []
    for cid in ordered_ids:
        entry = fused[cid]
        entry["rrf_score"] = round(scores[cid], 6)
        results.append(entry)
    return results


_BM25_CACHE: dict[str, BM25Index] = {}


def load_bm25_index_from_chunks(chunks_path: Path | str) -> BM25Index:
    """Load and cache a lightweight BM25 index from ``backend/chunks/chunks.jsonl``."""
    path = Path(chunks_path)
    key = str(path.resolve())
    if key in _BM25_CACHE:
        return _BM25_CACHE[key]

    index = BM25Index()
    if path.exists() and path.is_file():
        records: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        index.fit(records)
    _BM25_CACHE[key] = index
    return index


def clear_bm25_cache() -> None:
    """Clear the cached BM25 index (useful in tests or after document uploads)."""
    _BM25_CACHE.clear()
