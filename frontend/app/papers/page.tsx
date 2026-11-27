"use client";

import { FormEvent, useEffect, useState } from "react";
import AppShell from "../../components/AppShell";
import {
  api,
  DiscoveredPaper,
  Page,
  Paper,
  ProviderInfo,
  getErrorMessage,
  waitForJob
} from "../../lib/api";

type SearchResponse = {
  items: DiscoveredPaper[];
  total: number;
  provider: ProviderInfo;
};

type IngestResponse = {
  job: { id: string };
  provider: ProviderInfo;
};

export default function PapersPage() {
  const [tab, setTab] = useState<"discover" | "library">("discover");
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<DiscoveredPaper[]>([]);
  const [library, setLibrary] = useState<Paper[]>([]);
  const [provider, setProvider] = useState<ProviderInfo | null>(null);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  async function loadLibrary() {
    try {
      const page = await api<Page<Paper>>("/api/v1/papers?page=1&page_size=100");
      setLibrary(page.items);
    } catch (caught) {
      setError(getErrorMessage(caught, "Unable to load the paper library."));
    }
  }

  useEffect(() => {
    loadLibrary();
  }, []);

  async function search(event: FormEvent) {
    event.preventDefault();
    setLoading(true);
    setError("");
    setNotice("");
    try {
      const response = await api<SearchResponse>("/api/v1/papers/search", {
        method: "POST",
        body: JSON.stringify({
          query: query.trim(),
          sources: ["arxiv", "semantic_scholar"],
          limit: 12,
          year_from: null,
          year_to: null
        })
      });
      setResults(response.items);
      setProvider(response.provider);
    } catch (caught) {
      setError(getErrorMessage(caught, "Unable to search papers."));
    } finally {
      setLoading(false);
    }
  }

  async function ingest() {
    const papers = results
      .filter((paper) => selected.has(paperKey(paper)))
      .map((paper) => ({
        arxiv_id: paper.arxiv_id,
        doi: paper.doi,
        semantic_scholar_id: paper.semantic_scholar_id
      }));
    if (papers.length === 0) return;
    setLoading(true);
    setError("");
    setNotice("");
    try {
      const response = await api<IngestResponse>("/api/v1/papers/ingest", {
        method: "POST",
        body: JSON.stringify({ papers, force: false })
      });
      setProvider(response.provider);
      setNotice(`Ingest job ${response.job.id} was queued. Waiting for processing...`);
      setSelected(new Set());
      await loadLibrary();
      await waitForJob(response.job.id, 200);
      await loadLibrary();
      setNotice("Paper ingestion finished. Check each paper's processing status in your library.");
    } catch (caught) {
      setError(getErrorMessage(caught, "Unable to queue or complete paper ingestion."));
    } finally {
      setLoading(false);
    }
  }

  function togglePaper(paper: DiscoveredPaper) {
    const key = paperKey(paper);
    setSelected((current) => {
      const next = new Set(current);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  }

  return (
    <AppShell>
      <div className="standard-page">
        <header className="page-header">
          <div>
            <p className="eyebrow">Knowledge library</p>
            <h1>Papers</h1>
          </div>
          <div className="tab-group">
            <button className={tab === "discover" ? "active" : ""} onClick={() => setTab("discover")}>Discover</button>
            <button className={tab === "library" ? "active" : ""} onClick={() => setTab("library")}>My library</button>
          </div>
        </header>

        {tab === "discover" ? (
          <>
            <form className="search-card" onSubmit={search}>
              <div className="search-input-wrap">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="11" cy="11" r="7" /><path d="m20 20-4-4" /></svg>
                <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search arXiv and Semantic Scholar" minLength={2} required />
              </div>
              <button className="primary-button compact" type="submit" disabled={loading}>Search</button>
            </form>

            {provider?.is_mock && <div className="mock-banner">MOCK DATA — example papers, not live discovery</div>}
            {error && <div className="inline-error">{error}</div>}
            {notice && <div className="success-banner">{notice}</div>}

            {results.length > 0 && (
              <div className="paper-toolbar">
                <p>{results.length} papers found</p>
                <button className="primary-button compact" onClick={ingest} disabled={loading || selected.size === 0}>
                  Add selected ({selected.size})
                </button>
              </div>
            )}

            <div className="paper-grid">
              {results.map((paper) => (
                <article
                  key={paperKey(paper)}
                  className={`paper-card ${selected.has(paperKey(paper)) ? "selected" : ""}`}
                  onClick={() => togglePaper(paper)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === " ") {
                      event.preventDefault();
                      togglePaper(paper);
                    }
                  }}
                  role="checkbox"
                  aria-checked={selected.has(paperKey(paper))}
                  tabIndex={0}
                >
                  <div className="paper-card-top">
                    <span className="source-pill">{paper.source}</span>
                    {paper.paper_id && <span className="ingested-pill">Already in library</span>}
                    <span className="score">{paper.score ? `${Math.round(paper.score * 100)}%` : "—"}</span>
                  </div>
                  <h3>{paper.title}</h3>
                  <p className="authors">{paper.authors.join(", ")}</p>
                  <p className="abstract">{paper.abstract || "No abstract available."}</p>
                  <div className="paper-card-footer">
                    <span>{paper.publication_date || "Date unavailable"}</span>
                    {paper.source_url && <a href={paper.source_url} target="_blank" rel="noreferrer" onClick={(event) => event.stopPropagation()}>View paper</a>}
                  </div>
                </article>
              ))}
            </div>
          </>
        ) : (
          <div className="library-list">
            {library.map((paper) => (
              <article key={paper.id} className="library-row">
                <div>
                  <span className={`status-dot ${paper.processing_status}`} />
                  <strong>{paper.title}</strong>
                  <p>{paper.authors.join(", ")}</p>
                </div>
                <div className="library-status">
                  {paper.processing_status === "ready" && <span className="ready-pill">Ready</span>}
                  {paper.processing_status !== "ready" && <span className={`status-text ${paper.processing_status}`}>{paper.processing_status}</span>}
                  {paper.processing_error && <small>{paper.processing_error}</small>}
                </div>
              </article>
            ))}
            {library.length === 0 && <p className="empty-copy">Your paper library is empty.</p>}
          </div>
        )}
      </div>
    </AppShell>
  );
}

function paperKey(paper: DiscoveredPaper) {
  return paper.arxiv_id || paper.doi || paper.semantic_scholar_id || paper.title;
}
