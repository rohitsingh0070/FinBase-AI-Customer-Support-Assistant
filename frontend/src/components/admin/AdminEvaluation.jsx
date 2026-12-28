import { useCallback, useEffect, useState } from "react";
import {
  fetchEvaluationJobStatus,
  fetchEvaluationSummary,
  fetchPublicEvaluationSummary,
  triggerEvaluationRun,
} from "../../services/api.js";
import ErrorMessage from "../ErrorMessage.jsx";

function fmt(val, digits = 4) {
  if (val === null || val === undefined) return "—";
  return typeof val === "number" ? val.toFixed(digits) : String(val);
}

function fmtPct(val) {
  if (typeof val !== "number" || Number.isNaN(val)) return "—";
  return `${(val * 100).toFixed(1)}%`;
}

function fmtDate(iso) {
  if (!iso) return "Never";
  try {
    return new Date(iso).toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

function ProgressRing({ value, label, subtitle, accent = "#0b57d0" }) {
  const numeric = typeof value === "number" && !Number.isNaN(value) ? value : null;
  const pct = numeric !== null ? Math.max(0, Math.min(100, numeric * 100)) : 0;
  const radius = 30;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (pct / 100) * circumference;

  return (
    <div className="eval-kpi-card">
      <div className="eval-ring-wrap">
        <svg className="eval-ring" width="76" height="76" viewBox="0 0 76 76">
          <circle
            className="eval-ring__track"
            cx="38"
            cy="38"
            r={radius}
            strokeWidth="7"
            fill="none"
          />
          <circle
            className="eval-ring__fill"
            cx="38"
            cy="38"
            r={radius}
            strokeWidth="7"
            fill="none"
            stroke={numeric !== null ? accent : "#cbd5e1"}
            strokeDasharray={circumference}
            strokeDashoffset={offset}
            strokeLinecap="round"
            transform="rotate(-90 38 38)"
          />
        </svg>
        <span className="eval-ring__text">
          {numeric !== null ? `${Math.round(pct)}%` : "—"}
        </span>
      </div>
      <div className="eval-kpi-card__meta">
        <span className="eval-kpi-card__label">{label}</span>
        <strong className="eval-kpi-card__val">{numeric !== null ? numeric.toFixed(4) : "Not scored"}</strong>
        {subtitle && <span className="eval-kpi-card__sub">{subtitle}</span>}
      </div>
    </div>
  );
}

function ComparisonRow({ label, prev, curr, lowerIsBetter = false }) {
  const hasBoth = typeof prev === "number" && typeof curr === "number";
  const maxVal = Math.max(prev || 0, curr || 0, 0.001);
  const prevPct = typeof prev === "number" ? Math.min(100, (prev / (lowerIsBetter ? maxVal : 1)) * 100) : 0;
  const currPct = typeof curr === "number" ? Math.min(100, (curr / (lowerIsBetter ? maxVal : 1)) * 100) : 0;

  let deltaText = null;
  let deltaGood = true;
  if (hasBoth && !lowerIsBetter && prev > 0) {
    const ratio = curr / prev;
    if (Math.abs(ratio - 1) >= 0.05) {
      deltaText = `${ratio >= 1 ? "+" : ""}${Math.round((ratio - 1) * 100)}%`;
      deltaGood = ratio >= 1;
    }
  } else if (hasBoth && lowerIsBetter && curr !== prev) {
    deltaText = `${(curr - prev).toFixed(2)}`;
    deltaGood = curr < prev;
  }

  return (
    <div className="eval-comp-row">
      <div className="eval-comp-row__head">
        <span className="eval-comp-row__label">{label}</span>
        <div className="eval-comp-row__nums">
          <span className="eval-comp-row__old">{fmt(prev)}</span>
          <span className="eval-comp-row__arrow">→</span>
          <strong className="eval-comp-row__new">{fmt(curr)}</strong>
          {deltaText && (
            <span className={`eval-delta ${deltaGood ? "eval-delta--up" : "eval-delta--down"}`}>
              {deltaText}
            </span>
          )}
        </div>
      </div>
      <div className="eval-comp-bars">
        <div className="eval-comp-bar eval-comp-bar--old" style={{ width: `${prevPct}%` }} title={`Previous: ${fmt(prev)}`} />
        <div className="eval-comp-bar eval-comp-bar--new" style={{ width: `${currPct}%` }} title={`Current: ${fmt(curr)}`} />
      </div>
    </div>
  );
}

function AdminEvaluation({ readOnly = false } = {}) {
  const [summary, setSummary] = useState(null);
  const [job, setJob] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [caseFilter, setCaseFilter] = useState("all");
  const [searchTerm, setSearchTerm] = useState("");

  const loadSummary = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = readOnly
        ? await fetchPublicEvaluationSummary()
        : await fetchEvaluationSummary();
      setSummary(data);
      if (!readOnly && data.latest_job?.status === "running") {
        setJob(data.latest_job);
      }
    } catch (err) {
      setError(err?.message || "Failed to load evaluation reports.");
    } finally {
      setLoading(false);
    }
  }, [readOnly]);

  useEffect(() => {
    loadSummary();
  }, [loadSummary]);

  useEffect(() => {
    if (!job || job.status !== "running") return;
    const timer = window.setInterval(async () => {
      try {
        const updated = await fetchEvaluationJobStatus(job.job_id);
        setJob(updated);
        if (updated.status !== "running") {
          window.clearInterval(timer);
          await loadSummary();
        }
      } catch {
        window.clearInterval(timer);
      }
    }, 3000);
    return () => window.clearInterval(timer);
  }, [job, loadSummary]);

  const handleRun = async () => {
    setError(null);
    try {
      const started = await triggerEvaluationRun(8);
      setJob(started);
    } catch (err) {
      setError(err?.message || "Failed to start evaluation.");
    }
  };

  if (loading) {
    return (
      <div className="eval-dash">
        <div className="eval-skeleton">Loading RAG evaluation analytics...</div>
      </div>
    );
  }

  const ret = summary?.retrieval;
  const rag = summary?.rag;
  const cache = summary?.cache_stats;
  const cfg = summary?.runtime_config;
  const comp = summary?.baseline_comparison;
  const isRunning = job?.status === "running";

  const cases = Array.isArray(ret?.case_results) ? ret.case_results : [];
  const passedCount = cases.filter((c) => {
    const isOos = c.no_result_handling_correct !== undefined;
    return isOos
      ? c.no_result_handling_correct
      : c.expected_source_matched !== false && c.chunk_label_hit !== false;
  }).length;

  const filteredCases = cases.filter((c) => {
    const isOos = c.no_result_handling_correct !== undefined;
    const passed = isOos
      ? c.no_result_handling_correct
      : c.expected_source_matched !== false && c.chunk_label_hit !== false;
    if (caseFilter === "passed" && !passed) return false;
    if (caseFilter === "misses" && passed) return false;
    if (searchTerm.trim()) {
      const q = searchTerm.toLowerCase();
      return (
        String(c.query || "").toLowerCase().includes(q) ||
        String(c.id || "").toLowerCase().includes(q)
      );
    }
    return true;
  });

  const maxDist = Number(cfg?.max_distance || ret?.relevance_max_distance || 0.4);

  return (
    <div className="eval-dash">
      {/* Hero Banner */}
      <div className="eval-hero">
        <div className="eval-hero__left">
          <div className="eval-hero__eyebrow">
            <span className="eval-live-dot" />
            <span>FinBase RAG Intelligence</span>
          </div>
          <h2 className="eval-hero__title">Retrieval &amp; Answer Quality Analytics</h2>
          <p className="eval-hero__meta">
            LLM: <strong>{rag?.model_name || cfg?.llm_model || "gemini-3.5-flash-lite"}</strong>
            {" · "}
            Embeddings: <strong>{cfg?.embedding_model || ret?.embedding_model || "gemini-embedding-001"}</strong>
            {" · "}
            Updated <strong>{fmtDate(ret?.evaluated_at_utc || rag?.evaluated_at_utc)}</strong>
          </p>
          {cfg && (
            <div className="eval-hero__badges">
              <span className="eval-hero-pill">{cfg.collection_name}</span>
              <span className="eval-hero-pill">{cfg.embedding_dimension}-dim cosine</span>
              <span className="eval-hero-pill">max_distance {cfg.max_distance}</span>
              <span className="eval-hero-pill">
                {cfg.hybrid_search ? "Hybrid BM25 + RRF" : "Vector Search"}
              </span>
            </div>
          )}
        </div>
        <div className="eval-hero__actions">
          <button
            type="button"
            className="eval-btn eval-btn--ghost"
            onClick={loadSummary}
            disabled={loading}
          >
            Refresh
          </button>
          {!readOnly && (
            <button
              type="button"
              className="eval-btn eval-btn--primary"
              onClick={handleRun}
              disabled={isRunning}
            >
              {isRunning ? "Running Evaluation..." : "Run Evaluation"}
            </button>
          )}
        </div>
      </div>

      {summary?.warning && <div className="eval-warning">{summary.warning}</div>}
      {job?.status === "failed" && <div className="eval-warning">{job.error}</div>}
      <ErrorMessage message={error} onDismiss={() => setError(null)} />

      {/* Primary KPI Ring Cards */}
      <div className="eval-kpi-grid">
        <ProgressRing
          value={ret?.expected_source_match_rate}
          label="Source Match Rate"
          subtitle="All 6 FinBase PDFs"
          accent="#16a34a"
        />
        <ProgressRing
          value={ret?.no_result_accuracy}
          label="Abstention Accuracy"
          subtitle="Out-of-scope rejection"
          accent="#0b57d0"
        />
        <ProgressRing
          value={ret?.recall_at_k}
          label="Recall@5"
          subtitle="2× vs. MiniLM baseline"
          accent="#7c3aed"
        />
        <ProgressRing
          value={rag?.faithfulness_rate}
          label="Faithfulness (Auto)"
          subtitle="Context-grounded claims"
          accent="#0d9488"
        />
      </div>

      {/* Secondary Stat Strip */}
      <div className="eval-stats-strip">
        <div className="eval-stat">
          <span className="eval-stat__label">Precision@5</span>
          <strong className="eval-stat__val">{fmt(ret?.precision_at_k)}</strong>
        </div>
        <div className="eval-stat">
          <span className="eval-stat__label">MRR</span>
          <strong className="eval-stat__val">{fmt(ret?.mrr)}</strong>
        </div>
        <div className="eval-stat">
          <span className="eval-stat__label">Citation Validity</span>
          <strong className="eval-stat__val">{fmtPct(rag?.citation_validity_rate)}</strong>
        </div>
        <div className="eval-stat">
          <span className="eval-stat__label">Source Attribution</span>
          <strong className="eval-stat__val">{fmtPct(rag?.source_attribution_accuracy)}</strong>
        </div>
        <div className="eval-stat">
          <span className="eval-stat__label">Cache Hit Rate</span>
          <strong className="eval-stat__val">{cache ? fmtPct(cache.hit_rate) : "—"}</strong>
        </div>
        <div className="eval-stat">
          <span className="eval-stat__label">Cached Entries</span>
          <strong className="eval-stat__val">{cache ? `${cache.size}/${cache.max_entries}` : "—"}</strong>
        </div>
        <div className="eval-stat">
          <span className="eval-stat__label">Eval Cases</span>
          <strong className="eval-stat__val">{cases.length ? `${passedCount}/${cases.length} pass` : "—"}</strong>
        </div>
        <div className="eval-stat">
          <span className="eval-stat__label">Cache TTL</span>
          <strong className="eval-stat__val">{cache ? `${cache.ttl_seconds}s` : "—"}</strong>
        </div>
      </div>

      {/* Two-Column Visual Analytics */}
      <div className="eval-panels-grid">
        {comp?.previous && comp?.current && (
          <div className="eval-panel">
            <div className="eval-panel__head">
              <h3>Before vs. After Embedding Migration</h3>
              <div className="eval-legend">
                <span><i className="eval-dot eval-dot--old" /> MiniLM (384d)</span>
                <span><i className="eval-dot eval-dot--new" /> Gemini (768d)</span>
              </div>
            </div>
            <div className="eval-comp-list">
              <ComparisonRow label="Source Match Rate" prev={comp.previous.source_match_rate} curr={comp.current.source_match_rate} />
              <ComparisonRow label="No-Result Accuracy" prev={comp.previous.no_result_accuracy} curr={comp.current.no_result_accuracy} />
              <ComparisonRow label="Precision@5" prev={comp.previous.precision_at_5} curr={comp.current.precision_at_5} />
              <ComparisonRow label="Recall@5" prev={comp.previous.recall_at_5} curr={comp.current.recall_at_5} />
              <ComparisonRow label="MRR" prev={comp.previous.mrr} curr={comp.current.mrr} />
              <ComparisonRow label="Distance Threshold" prev={comp.previous.max_distance} curr={comp.current.max_distance} lowerIsBetter />
            </div>
          </div>
        )}

        <div className="eval-panel">
          <div className="eval-panel__head">
            <h3>RAG Quality &amp; Safety Breakdown</h3>
            <span className="eval-panel__tag">Automated Checks</span>
          </div>
          <div className="eval-quality-list">
            {[
              { label: "Expected Source Match", val: ret?.expected_source_match_rate, color: "#16a34a" },
              { label: "Out-of-Scope Abstention", val: ret?.no_result_accuracy, color: "#0b57d0" },
              { label: "Faithfulness (Auto)", val: rag?.faithfulness_rate, color: "#0d9488" },
              { label: "Citation Validity", val: rag?.citation_validity_rate, color: "#2563eb" },
              { label: "Source Attribution", val: rag?.source_attribution_accuracy, color: "#6366f1" },
              { label: "Recall@5", val: ret?.recall_at_k, color: "#7c3aed" },
              { label: "MRR", val: ret?.mrr, color: "#9333ea" },
            ].map((item) => {
              const pct = typeof item.val === "number" ? Math.max(0, Math.min(100, item.val * 100)) : 0;
              return (
                <div key={item.label} className="eval-qbar">
                  <div className="eval-qbar__top">
                    <span>{item.label}</span>
                    <strong>{fmtPct(item.val)}</strong>
                  </div>
                  <div className="eval-qbar__track">
                    <div
                      className="eval-qbar__fill"
                      style={{ width: `${pct}%`, backgroundColor: item.color }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Per-Question Results Table */}
      {cases.length > 0 && (
        <div className="eval-panel eval-panel--table">
          <div className="eval-table-toolbar">
            <div>
              <h3>Per-Question Retrieval Benchmark</h3>
              <p className="eval-table-sub">
                Showing {filteredCases.length} of {cases.length} evaluated queries · distance threshold ≤ {maxDist.toFixed(2)}
              </p>
            </div>
            <div className="eval-controls">
              <input
                type="search"
                className="eval-search"
                placeholder="Search query or case ID..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
              />
              <div className="eval-segmented" role="tablist">
                {[
                  { id: "all", label: `All (${cases.length})` },
                  { id: "passed", label: `Pass (${passedCount})` },
                  { id: "misses", label: `Misses (${cases.length - passedCount})` },
                ].map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    className={`eval-seg-btn ${caseFilter === tab.id ? "eval-seg-btn--active" : ""}`}
                    onClick={() => setCaseFilter(tab.id)}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="eval-table-wrap">
            <table className="eval-table">
              <thead>
                <tr>
                  <th>Case ID</th>
                  <th>Customer Query</th>
                  <th>Top Source</th>
                  <th>Cosine Distance</th>
                  <th>Result</th>
                </tr>
              </thead>
              <tbody>
                {filteredCases.map((c) => {
                  const isOos = c.no_result_handling_correct !== undefined;
                  const passed = isOos
                    ? c.no_result_handling_correct
                    : c.expected_source_matched !== false && c.chunk_label_hit !== false;
                  const topDist =
                    Array.isArray(c.top_distances) && c.top_distances.length > 0
                      ? c.top_distances[0]
                      : null;
                  const topSrc =
                    Array.isArray(c.top_sources) && c.top_sources.length > 0
                      ? c.top_sources[0]
                      : "Abstained (out of scope)";
                  const distPct = topDist !== null ? Math.min(100, (topDist / 0.6) * 100) : 0;

                  return (
                    <tr key={c.id || c.query}>
                      <td><code className="eval-code">{c.id}</code></td>
                      <td className="eval-query-cell">{c.query}</td>
                      <td>
                        <span className={`eval-source-tag ${isOos ? "eval-source-tag--oos" : ""}`}>
                          {topSrc}
                        </span>
                      </td>
                      <td>
                        {topDist !== null ? (
                          <div className="eval-dist-cell">
                            <span>{topDist.toFixed(3)}</span>
                            <div className="eval-dist-track">
                              <div
                                className="eval-dist-fill"
                                style={{
                                  width: `${distPct}%`,
                                  backgroundColor: topDist <= maxDist ? "#16a34a" : "#d97706",
                                }}
                              />
                            </div>
                          </div>
                        ) : (
                          "—"
                        )}
                      </td>
                      <td>
                        <span className={`eval-pill ${passed ? "eval-pill--pass" : "eval-pill--warn"}`}>
                          {passed ? "Pass" : isOos ? "Fail" : "Chunk miss"}
                        </span>
                      </td>
                    </tr>
                  );
                })}
                {filteredCases.length === 0 && (
                  <tr>
                    <td colSpan={5} style={{ textAlign: "center", padding: "1.5rem", color: "#64748b" }}>
                      No evaluation cases match your filter.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

export default AdminEvaluation;
