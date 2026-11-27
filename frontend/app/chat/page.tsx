"use client";

import { FormEvent, useEffect, useState } from "react";
import AppShell from "../../components/AppShell";
import {
  api,
  ExperimentConnection,
  Message,
  Page,
  Paper,
  Project,
  ResearchQueryResponse,
  Run,
  Session,
  SessionDetail,
  getErrorMessage,
  waitForJob
} from "../../lib/api";

type ProjectsResponse = {
  items: Project[];
};

type RunsResponse = {
  items: Run[];
};

export default function ChatPage() {
  const [sessions, setSessions] = useState<Session[]>([]);
  const [activeSession, setActiveSession] = useState<SessionDetail | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [papers, setPapers] = useState<Paper[]>([]);
  const [projects, setProjects] = useState<Project[]>([]);
  const [connectedProjects, setConnectedProjects] = useState<Project[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [selectedPaperIds, setSelectedPaperIds] = useState<string[]>([]);
  const [selectedProject, setSelectedProject] = useState("");
  const [selectedRunIds, setSelectedRunIds] = useState<string[]>([]);
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState("auto");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [contextError, setContextError] = useState("");

  async function loadSessions() {
    try {
      const page = await api<Page<Session>>("/api/v1/research/sessions?page=1&page_size=50");
      setSessions(page.items);
    } catch (caught) {
      setError(getErrorMessage(caught, "Unable to load sessions."));
    }
  }

  async function openSession(sessionId: string) {
    try {
      const detail = await api<SessionDetail>(`/api/v1/research/sessions/${sessionId}`);
      setActiveSession(detail);
      setMessages(detail.messages);
      setError("");
    } catch (caught) {
      setError(getErrorMessage(caught, "Unable to open session."));
    }
  }

  useEffect(() => {
    loadSessions();
  }, []);

  useEffect(() => {
    let cancelled = false;
    api<Page<Paper>>("/api/v1/papers?page=1&page_size=100")
      .then((page) => {
        if (!cancelled) setPapers(page.items);
      })
      .catch((caught: unknown) => {
        if (!cancelled) {
          setContextError(getErrorMessage(caught, "Unable to load paper context options."));
        }
      });
    api<ProjectsResponse>("/api/v1/experiments/projects")
      .then((response) => {
        if (!cancelled) setProjects(response.items);
      })
      .catch((caught: unknown) => {
        if (!cancelled) {
          setContextError(getErrorMessage(caught, "Unable to load experiment context options."));
        }
      });
    api<ExperimentConnection[]>("/api/v1/experiments/connections")
      .then((connections) => {
        if (!cancelled) {
          setConnectedProjects(connections.map((connection) => ({
            entity: connection.entity,
            name: connection.project,
            path: connection.path,
            description: connection.display_name,
            url: null,
            run_count: null,
            updated_at: connection.created_at
          })));
        }
      })
      .catch((caught: unknown) => {
        if (!cancelled) {
          setContextError(getErrorMessage(caught, "Unable to load saved W&B projects."));
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const experimentProjects = [
    ...projects,
    ...connectedProjects.filter(
      (connected) => !projects.some((project) => project.path === connected.path)
    )
  ];

  useEffect(() => {
    if (!selectedProject) {
      setRuns([]);
      setSelectedRunIds([]);
      return;
    }
    let cancelled = false;
    setRuns([]);
    setSelectedRunIds([]);
    api<RunsResponse>(
      `/api/v1/experiments/runs?project=${encodeURIComponent(selectedProject)}&limit=50`
    )
      .then((response) => {
        if (!cancelled) setRuns(response.items);
      })
      .catch((caught: unknown) => {
        if (!cancelled) {
          setContextError(getErrorMessage(caught, "Unable to load runs for this experiment."));
        }
      });
    return () => {
      cancelled = true;
    };
  }, [selectedProject]);

  async function newSession() {
    setActiveSession(null);
    setMessages([]);
  }

  function togglePaper(paperId: string) {
    setSelectedPaperIds((current) => {
      if (current.includes(paperId)) return current.filter((id) => id !== paperId);
      return current.length < 50 ? [...current, paperId] : current;
    });
  }

  function toggleRun(runId: string) {
    setSelectedRunIds((current) => {
      if (current.includes(runId)) return current.filter((id) => id !== runId);
      return current.length < 20 ? [...current, runId] : current;
    });
  }

  async function send(event: FormEvent) {
    event.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError("");
    try {
      const response = await api<ResearchQueryResponse>("/api/v1/research/query", {
        method: "POST",
        body: JSON.stringify({
          query: query.trim(),
          session_id: activeSession?.id || null,
          mode,
          paper_ids: selectedPaperIds,
          experiment: selectedProject
            ? { project: selectedProject, run_ids: selectedRunIds }
            : null,
          background: true
        })
      });
      setMessages((current) => [...current, response.user_message]);
      setQuery("");
      setActiveSession({
        id: response.session_id,
        title: activeSession?.title || response.user_message.content.slice(0, 48),
        created_at: "",
        updated_at: "",
        messages: []
      });
      if (response.assistant_message) {
        setMessages((current) => [...current, response.assistant_message as Message]);
      } else {
        await waitForJob(response.job.id, 80);
        const detail = await api<SessionDetail>(
          `/api/v1/research/sessions/${response.session_id}`
        );
        setActiveSession(detail);
        setMessages(detail.messages);
      }
      await loadSessions();
    } catch (caught) {
      setError(getErrorMessage(caught, "Unable to complete the research query."));
    } finally {
      setLoading(false);
    }
  }

  async function deleteSession(sessionId: string) {
    try {
      await api(`/api/v1/research/sessions/${sessionId}`, { method: "DELETE" });
      if (activeSession?.id === sessionId) newSession();
      await loadSessions();
    } catch (caught) {
      setError(getErrorMessage(caught, "Unable to delete session."));
    }
  }

  return (
    <AppShell>
      <div className="chat-layout">
        <aside className="chat-sidebar">
          <div className="chat-sidebar-header">
            <h2>Conversations</h2>
            <button className="new-chat-button" onClick={newSession} aria-label="New conversation">+</button>
          </div>
          <div className="session-list">
            {sessions.map((session) => (
              <button
                key={session.id}
                className={`session-item ${activeSession?.id === session.id ? "active" : ""}`}
                onClick={() => openSession(session.id)}
              >
                <span>{session.title}</span>
                <span
                  className="session-delete"
                  role="button"
                  aria-label={`Delete ${session.title}`}
                  tabIndex={0}
                  onClick={(event) => {
                    event.stopPropagation();
                    deleteSession(session.id);
                  }}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === " ") {
                      event.preventDefault();
                      event.stopPropagation();
                      deleteSession(session.id);
                    }
                  }}
                >
                  ×
                </span>
              </button>
            ))}
            {sessions.length === 0 && <p className="empty-copy">No conversations yet</p>}
          </div>
        </aside>

        <section className="chat-main">
          <header className="page-header">
            <div>
              <p className="eyebrow">AI research copilot</p>
              <h1>{activeSession?.title || "New research"}</h1>
            </div>
            <select
              className="mode-select"
              value={mode}
              onChange={(event) => setMode(event.target.value)}
              aria-label="Research mode"
            >
              <option value="auto">Auto</option>
              <option value="discovery">Discovery</option>
              <option value="paper_analysis">Paper analysis</option>
              <option value="experiment_analysis">Experiment analysis</option>
              <option value="recommendation">Recommendation</option>
            </select>
          </header>

          <div className="chat-thread">
            {messages.length === 0 && (
              <div className="chat-empty">
                <div className="empty-icon">RS</div>
                <h2>What would you like to investigate?</h2>
                <p>Ask a research question, compare methods, or explore experiment results.</p>
                <div className="prompt-grid">
                  {[
                    "Compare GRPO and PPO",
                    "Summarize recent advances in reinforcement learning",
                    "Find gaps in current research"
                  ].map((prompt) => (
                    <button key={prompt} onClick={() => setQuery(prompt)}>{prompt}</button>
                  ))}
                </div>
              </div>
            )}
            {messages.map((message) => (
              <ChatMessage key={message.id} message={message} />
            ))}
            {loading && (
              <div className="assistant-row">
                <div className="message-avatar">RS</div>
                <div className="typing"><span /><span /><span /></div>
              </div>
            )}
          </div>

          {error && <div className="inline-error">{error}</div>}
          <form className="chat-composer" onSubmit={send}>
            <div className="chat-contexts">
              <details className="context-picker">
                <summary>Papers{selectedPaperIds.length > 0 ? ` · ${selectedPaperIds.length}` : ""}</summary>
                <div className="context-options">
                  {papers.map((paper) => (
                    <label key={paper.id} className={paper.processing_status !== "ready" ? "unavailable" : ""}>
                      <input
                        type="checkbox"
                        checked={selectedPaperIds.includes(paper.id)}
                        disabled={paper.processing_status !== "ready"}
                        onChange={() => togglePaper(paper.id)}
                      />
                      <span>{paper.title}</span>
                      {paper.processing_status !== "ready" && <small>{paper.processing_status}</small>}
                    </label>
                  ))}
                  {papers.length === 0 && <p className="empty-copy">No library papers available.</p>}
                </div>
              </details>
              <div className="experiment-context">
                <select
                  className="context-select"
                  aria-label="Experiment project context"
                  value={selectedProject}
                  onChange={(event) => setSelectedProject(event.target.value)}
                >
                  <option value="">No experiment context</option>
                  {experimentProjects.map((project) => (
                    <option key={project.path} value={project.path}>{project.path}</option>
                  ))}
                </select>
                {selectedProject && (
                  <details className="context-picker">
                    <summary>Runs{selectedRunIds.length > 0 ? ` · ${selectedRunIds.length}` : ""}</summary>
                    <div className="context-options">
                      {runs.map((run) => (
                        <label key={run.id}>
                          <input
                            type="checkbox"
                            checked={selectedRunIds.includes(run.id)}
                            onChange={() => toggleRun(run.id)}
                          />
                          <span>{run.name}</span>
                          <small>{run.id}</small>
                        </label>
                      ))}
                      {runs.length === 0 && <p className="empty-copy">No runs available for this project.</p>}
                    </div>
                  </details>
                )}
              </div>
              {contextError && <p className="context-error" role="status">{contextError}</p>}
            </div>
            <textarea
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Ask a research question..."
              rows={2}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  event.currentTarget.form?.requestSubmit();
                }
              }}
            />
            <button className="send-button" type="submit" disabled={loading || !query.trim()} aria-label="Send question">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M22 2 11 13M22 2l-7 20-4-9-9-4Z" /></svg>
            </button>
          </form>
        </section>
      </div>
    </AppShell>
  );
}

function ChatMessage({ message }: { message: Message }) {
  const assistant = message.role === "assistant";
  const metadata = message.metadata as {
    steps?: Array<{ name: string; summary: string }>;
    recommendations?: Array<{ title: string; description: string }>;
    provider?: { is_mock?: boolean };
  };
  const provider = metadata.provider as { is_mock?: boolean } | undefined;
  return (
    <div className={assistant ? "assistant-row" : "user-row"}>
      {assistant && <div className="message-avatar">RS</div>}
      <div className={assistant ? "message assistant-message" : "message user-message"}>
        {provider?.is_mock && <span className="mock-badge">MOCK DATA</span>}
        <div className="markdown">
          {renderText(message.content, message.citations)}
        </div>
        {assistant && message.citations.length > 0 && (
          <div className="citation-list">
            {message.citations.map((citation) => (
              <a key={citation.ref} href={citation.url || "#"} target="_blank" rel="noreferrer">
                <span>[{citation.ref}]</span>
                <strong>{citation.title}</strong>
                {citation.year && <em>{citation.year}</em>}
              </a>
            ))}
          </div>
        )}
        {assistant && metadata.steps && metadata.steps.length > 0 && (
          <details className="trace-panel">
            <summary>How I got this</summary>
            {metadata.steps.map((step, index) => (
              <div className="trace-step" key={`${step.name}-${index}`}>
                <span>{index + 1}</span>
                <div><strong>{step.name}</strong><p>{step.summary}</p></div>
              </div>
            ))}
          </details>
        )}
        {assistant && metadata.recommendations && metadata.recommendations.length > 0 && (
          <div className="recommendation-grid">
            {metadata.recommendations.map((item) => (
              <article key={item.title}>
                <span>Recommendation</span>
                <strong>{item.title}</strong>
                <p>{item.description}</p>
              </article>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

function renderText(text: string, citations: Message["citations"]) {
  return text.split("\n").map((line, index) => (
    <p key={index}>
      {line.split(/(\[\d+\]|\*\*[^*]+\*\*)/g).map((part, partIndex) => {
        const citationMatch = /^\[(\d+)\]$/.exec(part);
        if (citationMatch) {
          const citation = citations.find(
            (item) => item.ref === Number(citationMatch[1])
          );
          return citation ? (
            <a
              className="inline-citation"
              href={citation.url || `#citation-${citation.ref}`}
              key={partIndex}
              target={citation.url ? "_blank" : undefined}
              rel={citation.url ? "noreferrer" : undefined}
              title={citation.title}
            >
              {part}
            </a>
          ) : part;
        }
        if (part.startsWith("**") && part.endsWith("**")) {
          return <strong key={partIndex}>{part.slice(2, -2)}</strong>;
        }
        return part;
      })}
    </p>
  ));
}
