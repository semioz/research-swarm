export type ProviderInfo = {
  integration: string;
  name: string;
  is_mock: boolean;
  available: boolean;
};

export type ApiError = {
  code: string;
  message: string;
  details: unknown;
  request_id: string;
};

export function getErrorMessage(error: unknown, fallback: string): string {
  if (typeof error !== "object" || error === null) return fallback;
  const apiError = error as Partial<ApiError>;
  if (typeof apiError.message !== "string") return fallback;
  return apiError.request_id
    ? `${apiError.message} Request ID: ${apiError.request_id}`
    : apiError.message;
}

export type AuthResponse = {
  access_token: string;
  token_type: string;
  expires_in: number;
  user: {
    id: string;
    email: string;
    full_name: string | null;
  };
};

export type Session = {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
};

export type Citation = {
  ref: number;
  source_type: "paper" | "experiment" | "web";
  title: string;
  paper_id: string | null;
  chunk_id: string | null;
  arxiv_id: string | null;
  doi: string | null;
  authors: string[];
  year: number | null;
  url: string | null;
  snippet: string | null;
  score: number | null;
  experiment_project: string | null;
  experiment_run_id: string | null;
};

export type Message = {
  id: string;
  session_id: string;
  role: "user" | "assistant" | "system" | "tool";
  content: string;
  citations: Citation[];
  metadata: Record<string, unknown>;
  created_at: string;
};

export type SessionDetail = Session & {
  messages: Message[];
};

export type Paper = {
  id: string;
  arxiv_id: string | null;
  doi: string | null;
  semantic_scholar_id: string | null;
  title: string;
  abstract: string | null;
  authors: string[];
  publication_date: string | null;
  source_url: string | null;
  pdf_url: string | null;
  source: string;
  processing_status: "pending" | "processing" | "ready" | "failed";
  processing_error: string | null;
  metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
};

export type DiscoveredPaper = {
  title: string;
  abstract: string | null;
  authors: string[];
  publication_date: string | null;
  arxiv_id: string | null;
  doi: string | null;
  semantic_scholar_id: string | null;
  source_url: string | null;
  pdf_url: string | null;
  source: string;
  citation_count: number | null;
  score: number | null;
  paper_id: string | null;
  processing_status: string | null;
};

export type Page<T> = {
  items: T[];
  total: number;
  page: number;
  page_size: number;
};

export type Job = {
  id: string;
  job_type: "research_query" | "paper_ingest";
  status: "queued" | "running" | "succeeded" | "failed";
  session_id: string | null;
  result: Record<string, unknown> | null;
  error: string | null;
  created_at: string;
  updated_at: string;
  started_at: string | null;
  finished_at: string | null;
};

export type ResearchQueryResponse = {
  session_id: string;
  job: Job;
  user_message: Message;
  assistant_message: Message | null;
  provider: ProviderInfo;
};

export type Project = {
  entity: string;
  name: string;
  path: string;
  description: string | null;
  url: string | null;
  run_count: number | null;
  updated_at: string | null;
};

export type ExperimentConnection = {
  id: string;
  provider: "wandb";
  entity: string;
  project: string;
  display_name: string | null;
  created_at: string;
  path: string;
};

export type Run = {
  id: string;
  project: string;
  name: string;
  state: string;
  created_at: string | null;
  tags: string[];
  config: Record<string, unknown>;
  summary_metrics: Record<string, unknown>;
  url: string | null;
  history?: Record<string, Array<{ step: number; value: number | null }>>;
};

export function getToken(): string | null {
  if (typeof window === "undefined") return null;
  return window.localStorage.getItem("research_swarm_token");
}

export function setAuth(auth: AuthResponse): void {
  window.localStorage.setItem("research_swarm_token", auth.access_token);
  window.localStorage.setItem("research_swarm_user", JSON.stringify(auth.user));
}

export function clearAuth(): void {
  window.localStorage.removeItem("research_swarm_token");
  window.localStorage.removeItem("research_swarm_user");
}

export async function api<T>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const token = getToken();
  const headers = new Headers(options.headers);
  if (options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  if (token) headers.set("Authorization", `Bearer ${token}`);

  const response = await fetch(path, { ...options, headers });
  if (response.status === 204) return undefined as T;

  const responseText = await response.text();
  let data: unknown;
  try {
    data = responseText ? JSON.parse(responseText) : null;
  } catch {
    const requestId = response.headers.get("X-Request-ID") || "";
    throw {
      code: response.ok ? "INVALID_RESPONSE" : "NON_JSON_ERROR_RESPONSE",
      message: response.ok
        ? `The server returned an invalid response (HTTP ${response.status}).`
        : `The API returned HTTP ${response.status} without a JSON error response. Check that FastAPI is running at http://localhost:8000.`,
      details: null,
      request_id: requestId
    } satisfies ApiError;
  }

  if (!response.ok) {
    if (
      typeof data === "object" &&
      data !== null &&
      "error" in data &&
      typeof data.error === "object" &&
      data.error !== null
    ) {
      const error = data.error as ApiError;
      if (
        typeof window !== "undefined" &&
        (error.code === "TOKEN_EXPIRED" ||
          error.code === "INVALID_TOKEN" ||
          error.code === "UNAUTHORIZED")
      ) {
        clearAuth();
        window.dispatchEvent(new Event("research-swarm-auth-expired"));
      }
      throw error;
    }
    throw {
      code: `HTTP_${response.status}`,
      message: `The API returned HTTP ${response.status} without a standard error body.`,
      details: null,
      request_id: response.headers.get("X-Request-ID") || ""
    } satisfies ApiError;
  }
  return data as T;
}

export async function waitForJob(
  jobId: string,
  maxAttempts = 120,
  intervalMs = 1500
): Promise<Job> {
  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    const job = await api<Job>(`/api/v1/jobs/${encodeURIComponent(jobId)}`);
    if (job.status === "succeeded") return job;
    if (job.status === "failed") {
      throw {
        code: "JOB_FAILED",
        message: job.error || "The background job failed.",
        details: { job_id: job.id },
        request_id: ""
      } satisfies ApiError;
    }
    await new Promise((resolve) => window.setTimeout(resolve, intervalMs));
  }
  throw {
    code: "JOB_TIMEOUT",
    message: "The job is still running. Check the jobs list to see its latest status.",
    details: { job_id: jobId },
    request_id: ""
  } satisfies ApiError;
}
