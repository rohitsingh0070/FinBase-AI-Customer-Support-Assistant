import { useState } from "react";

/**
 * Consolidates duplicate (document, page) citations while preserving section notes
 * and keeping the highest backend-computed relevance score.
 */
function consolidateSources(sources) {
  const byKey = new Map();
  for (const src of sources) {
    if (!src?.document) continue;
    const pageKey = src.page ?? "";
    const key = `${src.document}::${pageKey}`;
    const score =
      typeof src.similarity_score === "number" ? src.similarity_score : null;

    if (!byKey.has(key)) {
      byKey.set(key, {
        document: src.document,
        page: src.page,
        chunk_id: src.chunk_id,
        sections: src.section ? [src.section] : [],
        similarity_score: score,
      });
    } else {
      const existing = byKey.get(key);
      if (src.section && !existing.sections.includes(src.section)) {
        existing.sections.push(src.section);
      }
      if (
        score !== null &&
        (existing.similarity_score === null || score > existing.similarity_score)
      ) {
        existing.similarity_score = score;
      }
    }
  }
  return Array.from(byKey.values());
}

function formatConfidenceBadge(score) {
  if (typeof score !== "number" || Number.isNaN(score)) return null;
  const pct = Math.max(0, Math.min(100, Math.round(score * 100)));
  const tier = pct >= 72 ? "high" : pct >= 60 ? "medium" : "low";
  return { label: `${pct}% match`, tier };
}

/**
 * Displays verified, consolidated source citations returned by the FastAPI backend.
 * Never invents or modifies citations on the frontend.
 */
function SourceCitations({ sources }) {
  const [expanded, setExpanded] = useState(false);

  if (!Array.isArray(sources) || sources.length === 0) {
    return null;
  }

  const uniqueSources = consolidateSources(sources);
  const label =
    uniqueSources.length === 1
      ? "1 source cited"
      : `${uniqueSources.length} sources cited`;

  return (
    <div className="citations">
      <button
        type="button"
        className="citations__toggle"
        onClick={() => setExpanded((prev) => !prev)}
        aria-expanded={expanded}
      >
        <span>{label}</span>
        <span className="citations__chevron" aria-hidden="true">
          {expanded ? "▲" : "▼"}
        </span>
      </button>

      {expanded && (
        <ul className="citations__list">
          {uniqueSources.map((src, idx) => {
            const badge = formatConfidenceBadge(src.similarity_score);
            return (
              <li
                key={`${src.document}-${src.page ?? idx}`}
                className="citations__item"
              >
                <span className="citations__doc">{src.document}</span>
                {src.page !== undefined && src.page !== null && (
                  <span className="citations__page">Page {src.page}</span>
                )}
                {badge && (
                  <span
                    className={`citations__score citations__score--${badge.tier}`}
                    title={`Semantic similarity score: ${src.similarity_score.toFixed(3)}`}
                  >
                    {badge.label}
                  </span>
                )}
                {src.sections.length > 0 && (
                  <span className="citations__section">
                    {src.sections.join(" · ")}
                  </span>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}

export default SourceCitations;
