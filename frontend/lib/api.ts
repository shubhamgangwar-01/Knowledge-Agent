export type RunStatus = "queued" | "running" | "done" | "error";

export interface RunResponse {
  run_id: string;
  person_name: string;
  status: RunStatus;
  message: string;
}

export interface StatusResponse {
  status: RunStatus;
  person_name: string;
  stats?: Record<string, unknown>;
  error?: string;
}

export async function startRun(personName: string): Promise<RunResponse> {
  const res = await fetch("/api/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ person_name: personName }),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function getStatus(runId: string): Promise<StatusResponse> {
  const res = await fetch(`/api/status/${runId}`);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json();
}

export function datasetUrl(personName: string): string {
  return `/api/dataset/${encodeURIComponent(personName)}`;
}

export function sftDatasetUrl(personName: string): string {
  return `/api/sft/${encodeURIComponent(personName)}`;
}
