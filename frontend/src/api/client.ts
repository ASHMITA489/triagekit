// Typed fetch wrapper + TanStack Query hooks. Types come from schema.d.ts, which is generated
// from the FastAPI OpenAPI schema (`make gen-types`); never edit them by hand.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { components } from "./schema";

type S = components["schemas"];
export type TicketListItem = S["TicketListItem"];
export type TicketListOut = S["TicketListOut"];
export type TicketDetail = S["TicketDetail"];
export type Prediction = S["PredictionOut"];
export type Source = S["SourceOut"];
export type FeedbackIn = S["FeedbackIn"];
export type Feedback = S["FeedbackOut"];
export type IngestOut = S["IngestOut"];
export type WorkspaceSummary = S["WorkspaceSummary"];
export type WorkspaceDetail = S["WorkspaceDetail"];
export type ReindexOut = S["ReindexOut"];
export type MetricsOut = S["MetricsOut"];
export type Priority = NonNullable<TicketListItem["priority"]>;
export type Status = TicketListItem["status"];

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let message = res.statusText;
    try {
      const body = await res.json();
      message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* keep statusText */
    }
    throw new ApiError(res.status, message);
  }
  return res.json() as Promise<T>;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export type TicketFilters = {
  category?: string;
  priority?: Priority;
  status?: Status;
  escalated?: boolean;
  max_confidence?: number;
};

const isBusy = (s: Status) => s === "new" || s === "processing";
const POLL_MS = 2000;

export function useWorkspaces() {
  return useQuery({
    queryKey: ["workspaces"],
    queryFn: () => request<WorkspaceSummary[]>("/api/workspaces"),
  });
}

export function useWorkspace(name: string) {
  return useQuery({
    queryKey: ["workspace", name],
    queryFn: () => request<WorkspaceDetail>(`/api/workspaces/${encodeURIComponent(name)}`),
    enabled: !!name,
  });
}

export function useTickets(workspace: string, filters: TicketFilters) {
  const params = new URLSearchParams({ workspace, limit: "200" });
  for (const [k, v] of Object.entries(filters)) {
    if (v !== undefined && v !== "") params.set(k, String(v));
  }
  return useQuery({
    queryKey: ["tickets", workspace, filters],
    queryFn: () => request<TicketListOut>(`/api/tickets?${params}`),
    enabled: !!workspace,
    // Poll while anything is still being processed by the background worker.
    refetchInterval: (q) => (q.state.data?.items.some((t) => isBusy(t.status)) ? POLL_MS : false),
  });
}

export function useTicket(id: number) {
  return useQuery({
    queryKey: ["ticket", id],
    queryFn: () => request<TicketDetail>(`/api/tickets/${id}`),
    refetchInterval: (q) => (q.state.data && isBusy(q.state.data.status) ? POLL_MS : false),
  });
}

export function useMetrics(workspace: string) {
  return useQuery({
    queryKey: ["metrics", workspace],
    queryFn: () => request<MetricsOut>(`/api/metrics?workspace=${encodeURIComponent(workspace)}`),
    enabled: !!workspace,
  });
}

function useInvalidate() {
  const qc = useQueryClient();
  return (...keys: string[]) => keys.forEach((k) => qc.invalidateQueries({ queryKey: [k] }));
}

export function useFeedback(ticketId: number) {
  const invalidate = useInvalidate();
  return useMutation({
    mutationFn: (body: FeedbackIn) =>
      request<Feedback>(`/api/tickets/${ticketId}/feedback`, json(body)),
    onSuccess: () => invalidate("ticket", "tickets", "metrics"),
  });
}

export function useReprocess(ticketId: number) {
  const invalidate = useInvalidate();
  return useMutation({
    mutationFn: () => request<TicketDetail>(`/api/tickets/${ticketId}/reprocess`, { method: "POST" }),
    onSuccess: () => invalidate("ticket", "tickets"),
  });
}

export function usePasteTicket() {
  const invalidate = useInvalidate();
  return useMutation({
    mutationFn: (body: { workspace: string; subject: string; body: string }) =>
      request<IngestOut>("/api/tickets/ingest/text", json(body)),
    onSuccess: () => invalidate("tickets", "workspaces", "metrics"),
  });
}

export function useUploadCsv() {
  const invalidate = useInvalidate();
  return useMutation({
    mutationFn: ({ workspace, file }: { workspace: string; file: File }) => {
      const form = new FormData();
      form.append("workspace", workspace);
      form.append("file", file);
      return request<IngestOut>("/api/tickets/ingest/csv", { method: "POST", body: form });
    },
    onSuccess: () => invalidate("tickets", "workspaces", "metrics"),
  });
}

export function useReindex(workspace: string) {
  const invalidate = useInvalidate();
  return useMutation({
    mutationFn: () =>
      request<ReindexOut>(`/api/workspaces/${encodeURIComponent(workspace)}/reindex`, {
        method: "POST",
      }),
    onSuccess: () => invalidate("workspace", "workspaces"),
  });
}
