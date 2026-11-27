"use client";

import { FormEvent, useEffect, useState } from "react";
import AppShell from "../../components/AppShell";
import {
  api,
  ExperimentConnection,
  Project,
  ProviderInfo,
  Run,
  getErrorMessage
} from "../../lib/api";

type ProjectsResponse = {
  items: Project[];
  provider: ProviderInfo;
};

type RunsResponse = {
  project: string;
  items: Run[];
  provider: ProviderInfo;
};

type RunDetailResponse = {
  run: Run;
  provider: ProviderInfo;
};

type Comparison = {
  summary?: string | null;
  metrics?: Record<string, Record<string, { last: number | null }>>;
  config_diff?: Record<string, Record<string, unknown>>;
};

type ConnectionForm = {
  entity: string;
  project: string;
  display_name: string;
};

export default function ExperimentsPage() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [connections, setConnections] = useState<ExperimentConnection[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [selectedProject, setSelectedProject] = useState("");
  const [selectedRun, setSelectedRun] = useState<Run | null>(null);
  const [provider, setProvider] = useState<ProviderInfo | null>(null);
  const [error, setError] = useState("");
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [selectedMetric, setSelectedMetric] = useState("loss");
  const [connectionForm, setConnectionForm] = useState<ConnectionForm>({
    entity: "",
    project: "",
    display_name: ""
  });
  const [connectionError, setConnectionError] = useState("");
  const [connectionNotice, setConnectionNotice] = useState("");
  const [connectionBusy, setConnectionBusy] = useState(false);

  const projectOptions = [
    ...projects,
    ...connections
      .filter((connection) => !projects.some((project) => project.path === connection.path))
      .map((connection) => ({
        entity: connection.entity,
        name: connection.project,
        path: connection.path,
        description: connection.display_name,
        url: null,
        run_count: null,
        updated_at: connection.created_at
      }))
  ];

  async function loadProjects() {
    try {
      const response = await api<ProjectsResponse>("/api/v1/experiments/projects");
      setProjects(response.items);
      setProvider(response.provider);
      if (response.items[0]) {
        setSelectedProject(response.items[0].path);
        await loadRuns(response.items[0].path);
      }
    } catch (caught) {
      setError(getErrorMessage(caught, "Unable to load W&B projects."));
    }
  }

  async function loadRuns(project: string) {
    setSelectedProject(project);
    setSelectedRun(null);
    setComparison(null);
    setSelectedIds(new Set());
    try {
      const response = await api<RunsResponse>(
        `/api/v1/experiments/runs?project=${encodeURIComponent(project)}&limit=50`
      );
      setRuns(response.items);
      setProvider(response.provider);
      if (response.items[0]) await openRun(project, response.items[0].id);
    } catch (caught) {
      setError(getErrorMessage(caught, "Unable to load experiment runs."));
    }
  }

  async function loadConnections() {
    try {
      const response = await api<ExperimentConnection[]>("/api/v1/experiments/connections");
      setConnections(response);
    } catch (caught) {
      setConnectionError(getErrorMessage(caught, "Unable to load saved W&B projects."));
    }
  }

  async function saveConnection(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setConnectionBusy(true);
    setConnectionError("");
    setConnectionNotice("");
    try {
      const connection = await api<ExperimentConnection>("/api/v1/experiments/connections", {
        method: "POST",
        body: JSON.stringify({
          provider: "wandb",
          entity: connectionForm.entity.trim(),
          project: connectionForm.project.trim(),
          display_name: connectionForm.display_name.trim() || null
        })
      });
      setConnections((current) => [...current, connection]);
      setConnectionForm({ entity: "", project: "", display_name: "" });
      setConnectionNotice(`${connection.path} was added to your saved projects.`);
    } catch (caught) {
      setConnectionError(getErrorMessage(caught, "Unable to save this W&B project."));
    } finally {
      setConnectionBusy(false);
    }
  }

  async function removeConnection(connection: ExperimentConnection) {
    if (!window.confirm(`Remove ${connection.path} from your saved projects?`)) return;
    setConnectionError("");
    setConnectionNotice("");
    try {
      await api(`/api/v1/experiments/connections/${connection.id}`, { method: "DELETE" });
      setConnections((current) => current.filter((item) => item.id !== connection.id));
      setConnectionNotice(`${connection.path} was removed from your saved projects.`);
      if (selectedProject === connection.path && !projects.some((item) => item.path === connection.path)) {
        const fallbackProject = projects[0]?.path || "";
        if (fallbackProject) {
          await loadRuns(fallbackProject);
        } else {
          setSelectedProject("");
          setRuns([]);
          setSelectedRun(null);
        }
      }
    } catch (caught) {
      setConnectionError(getErrorMessage(caught, "Unable to remove this W&B project."));
    }
  }

  async function openRun(project: string, runId: string) {
    try {
      const response = await api<RunDetailResponse>(
        `/api/v1/experiments/runs/${encodeURIComponent(runId)}?project=${encodeURIComponent(project)}&include_history=true`
      );
      setSelectedRun(response.run);
      setSelectedMetric(
        Object.keys(response.run.history || {}).includes(selectedMetric)
          ? selectedMetric
          : Object.keys(response.run.history || {})[0] || "loss"
      );
      setProvider(response.provider);
    } catch (caught) {
      setError(getErrorMessage(caught, "Unable to open the run."));
    }
  }

  async function compare() {
    if (!selectedProject || selectedIds.size < 2) return;
    try {
      const response = await api<{ comparison: Comparison; provider: ProviderInfo }>(
        "/api/v1/experiments/compare",
        {
          method: "POST",
          body: JSON.stringify({
            project: selectedProject,
            run_ids: Array.from(selectedIds),
            metric_keys: ["loss", "reward"]
          })
        }
      );
      setComparison(response.comparison);
      setProvider(response.provider);
    } catch (caught) {
      setError(getErrorMessage(caught, "Unable to compare runs."));
    }
  }

  useEffect(() => {
    loadProjects();
    loadConnections();
  }, []);

  function toggleRun(id: string) {
    setSelectedIds((current) => {
      const next = new Set(current);
      if (next.has(id)) next.delete(id);
      else if (next.size < 10) next.add(id);
      return next;
    });
  }

  return (
    <AppShell>
      <div className="standard-page experiments-page">
        <header className="page-header">
          <div>
            <p className="eyebrow">Weights & Biases</p>
            <h1>Experiments</h1>
          </div>
          {selectedProject && (
            <select
              className="project-select"
              value={selectedProject}
              onChange={(event) => loadRuns(event.target.value)}
            >
              {projectOptions.map((project) => (
                <option key={project.path} value={project.path}>{project.path}</option>
              ))}
            </select>
          )}
        </header>

        <details className="connections-panel">
          <summary>
            <span>Saved W&B projects</span>
            <span className="connection-count">{connections.length}</span>
          </summary>
          <div className="connections-content">
            <div className="connection-list">
              {connections.map((connection) => (
                <article className="connection-item" key={connection.id}>
                  <div>
                    <strong>{connection.display_name || connection.path}</strong>
                    <span>{connection.path}</span>
                  </div>
                  <div className="connection-actions">
                    <button
                      className="connection-open"
                      type="button"
                      onClick={() => loadRuns(connection.path)}
                    >
                      View runs
                    </button>
                    <button
                      className="connection-remove"
                      type="button"
                      onClick={() => removeConnection(connection)}
                      aria-label={`Remove ${connection.path}`}
                    >
                      Remove
                    </button>
                  </div>
                </article>
              ))}
              {connections.length === 0 && (
                <p className="empty-copy">No saved projects yet. Add a W&B project to keep it handy.</p>
              )}
            </div>
            <form className="connection-form" onSubmit={saveConnection}>
              <h2>Add a W&B project</h2>
              <p>Save a project reference for your account. API keys are not stored here.</p>
              <label>
                Entity
                <input
                  value={connectionForm.entity}
                  onChange={(event) => setConnectionForm((current) => ({ ...current, entity: event.target.value }))}
                  pattern="[A-Za-z0-9_.\-]+"
                  maxLength={128}
                  required
                />
              </label>
              <label>
                Project
                <input
                  value={connectionForm.project}
                  onChange={(event) => setConnectionForm((current) => ({ ...current, project: event.target.value }))}
                  pattern="[A-Za-z0-9_.\-]+"
                  maxLength={128}
                  required
                />
              </label>
              <label>
                Display name <span>Optional</span>
                <input
                  value={connectionForm.display_name}
                  onChange={(event) => setConnectionForm((current) => ({ ...current, display_name: event.target.value }))}
                  maxLength={255}
                />
              </label>
              <button className="primary-button compact" type="submit" disabled={connectionBusy}>
                {connectionBusy ? "Saving..." : "Save project"}
              </button>
            </form>
          </div>
          {connectionError && <div className="inline-error connection-feedback">{connectionError}</div>}
          {connectionNotice && <div className="success-banner connection-feedback">{connectionNotice}</div>}
        </details>

        {provider?.is_mock && <div className="mock-banner">MOCK DATA — example W&B results</div>}
        {error && <div className="inline-error">{error}</div>}

        <div className="experiment-layout">
          <aside className="run-list">
            <div className="run-list-header">
              <span>Runs</span>
              <button className="compare-button" onClick={compare} disabled={selectedIds.size < 2}>
                Compare {selectedIds.size > 0 ? `(${selectedIds.size})` : ""}
              </button>
            </div>
            {runs.map((run) => (
              <button
                key={run.id}
                className={`run-row ${selectedRun?.id === run.id ? "active" : ""}`}
                onClick={() => openRun(selectedProject, run.id)}
              >
                <span
                  className={`run-check ${selectedIds.has(run.id) ? "checked" : ""}`}
                  role="checkbox"
                  aria-checked={selectedIds.has(run.id)}
                  tabIndex={0}
                  onClick={(event) => {
                    event.stopPropagation();
                    toggleRun(run.id);
                  }}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === " ") {
                      event.preventDefault();
                      event.stopPropagation();
                      toggleRun(run.id);
                    }
                  }}
                />
                <div>
                  <strong>{run.name}</strong>
                  <p>{run.id}</p>
                </div>
                <span className={`run-state ${run.state}`}>{run.state}</span>
              </button>
            ))}
            {runs.length === 0 && <p className="empty-copy">No runs found</p>}
          </aside>

          <section className="run-detail">
            {selectedRun ? (
              <>
                <div className="run-detail-header">
                  <div>
                    <p className="eyebrow">{selectedRun.project}</p>
                    <h2>{selectedRun.name}</h2>
                  </div>
                  {selectedRun.url && <a className="external-link" href={selectedRun.url} target="_blank" rel="noreferrer">Open in W&B</a>}
                </div>
                <div className="metric-cards">
                  {Object.entries(selectedRun.summary_metrics).slice(0, 4).map(([key, value]) => (
                    <article key={key}>
                      <span>{key}</span>
                      <strong>{typeof value === "number" ? value.toFixed(4) : String(value)}</strong>
                    </article>
                  ))}
                </div>
                {comparison && (
                  <div className="comparison-summary">
                    <span>Comparison summary</span>
                    <p>{comparison.summary || "The selected runs have been compared."}</p>
                    {comparison.metrics && Object.keys(comparison.metrics).length > 0 && (
                      <div className="comparison-table">
                        {Object.entries(comparison.metrics).map(([metric, values]) => (
                          <div key={metric}>
                            <strong>{metric}</strong>
                            {Object.entries(values).map(([runId, stats]) => (
                              <span key={runId}>{runId}: {stats.last ?? "—"}</span>
                            ))}
                          </div>
                        ))}
                      </div>
                    )}
                    {comparison.config_diff && Object.keys(comparison.config_diff).length > 0 && (
                      <div className="comparison-config">
                        <strong>Different configuration</strong>
                        {Object.entries(comparison.config_diff).map(([key, values]) => (
                          <span key={key}>{key}: {JSON.stringify(values)}</span>
                        ))}
                      </div>
                    )}
                  </div>
                )}
                <div className="chart-card">
                  <div className="chart-card-header">
                    <h3>Training history</h3>
                    {Object.keys(selectedRun.history || {}).length > 0 ? (
                      <select
                        className="metric-select"
                        aria-label="Chart metric"
                        value={selectedMetric}
                        onChange={(event) => setSelectedMetric(event.target.value)}
                      >
                        {Object.keys(selectedRun.history || {}).map((metric) => (
                          <option key={metric} value={metric}>{metric}</option>
                        ))}
                      </select>
                    ) : <span>{selectedMetric}</span>}
                  </div>
                  <MetricChart history={selectedRun.history} metric={selectedMetric} />
                </div>
                <div className="config-card">
                  <h3>Configuration</h3>
                  <div className="config-grid">
                    {Object.entries(selectedRun.config).map(([key, value]) => (
                      <div key={key}><span>{key}</span><strong>{typeof value === "object" ? JSON.stringify(value) : String(value)}</strong></div>
                    ))}
                  </div>
                </div>
              </>
            ) : (
              <div className="run-empty">Select a run to inspect metrics and configuration.</div>
            )}
          </section>
        </div>
      </div>
    </AppShell>
  );
}

function MetricChart({ history, metric }: { history: Run["history"]; metric: string }) {
  const points = history?.[metric] || [];
  if (points.length === 0) {
    return <div className="chart-empty">No history available</div>;
  }
  const validPoints = points.filter(
    (point): point is { step: number; value: number } =>
      point.value !== null && Number.isFinite(point.value)
  );
  if (validPoints.length === 0) {
    return <div className="chart-empty">No numeric history available</div>;
  }
  const values = validPoints.map((point) => point.value);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min || 1;
  return (
    <svg className="metric-chart" viewBox="0 0 800 220" preserveAspectRatio="none">
      {[1, 2, 3, 4].map((line) => (
        <line key={line} x1="0" x2="800" y1={line * 44} y2={line * 44} className="chart-grid-line" />
      ))}
      <polyline
        points={validPoints.map((point, index) => {
          const x = validPoints.length === 1 ? 400 : (index / (validPoints.length - 1)) * 800;
          const y = 200 - ((point.value - min) / range) * 180;
          return `${x},${y}`;
        }).join(" ")}
        className="chart-line"
      />
    </svg>
  );
}
