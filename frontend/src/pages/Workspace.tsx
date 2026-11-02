import { type FormEvent, useState } from "react";
import { useNavigate } from "react-router-dom";
import { usePasteTicket, useReindex, useUploadCsv, useWorkspace } from "../api/client";
import { useWorkspaceContext } from "../workspace";

type EscalationConfig = {
  always_escalate_keywords: string[];
  escalate_on_risk_flags: string[];
  min_confidence: number;
  escalate_on_sentiment: string[];
  escalate_if_no_grounding: boolean;
  escalate_on_citation_violation: boolean;
};

const card = "rounded-lg border border-slate-200 bg-white p-4";
const button =
  "rounded-md bg-slate-900 px-3 py-1.5 text-sm font-medium text-white hover:bg-slate-800 disabled:opacity-50";

export default function Workspace() {
  const { workspace } = useWorkspaceContext();
  const { data: ws } = useWorkspace(workspace);
  const reindex = useReindex(workspace);
  const upload = useUploadCsv();
  const paste = usePasteTicket();
  const navigate = useNavigate();
  const [subject, setSubject] = useState("");
  const [body, setBody] = useState("");
  const [file, setFile] = useState<File | null>(null);

  if (!ws) return <p className="text-sm text-slate-500">Loading…</p>;
  const cfg = ws.config as {
    priority_rubric: Record<string, string>;
    escalation: EscalationConfig;
    tone: { style: string; sign_off: string };
    skip_draft_categories: string[];
    corrections: { top_k: number };
    kb: { top_k: number; chunk_size: number };
  };

  const submitPaste = (e: FormEvent) => {
    e.preventDefault();
    paste.mutate(
      { workspace, subject, body },
      {
        onSuccess: (r) => {
          setSubject("");
          setBody("");
          navigate(`/tickets/${r.ticket_ids[0]}`);
        },
      },
    );
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold">{ws.product_name || ws.name}</h1>
        <p className="text-sm text-slate-500">{ws.description}</p>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <form className={`${card} space-y-2`} onSubmit={submitPaste}>
          <h2 className="text-sm font-semibold">Paste a ticket</h2>
          <input
            className="w-full rounded-md border border-slate-300 px-3 py-1.5 text-sm"
            placeholder="Subject (optional)"
            value={subject}
            onChange={(e) => setSubject(e.target.value)}
          />
          <textarea
            className="h-32 w-full rounded-md border border-slate-300 px-3 py-2 text-sm"
            placeholder="Ticket text. Emails, phone numbers and card numbers are masked before anything is stored."
            value={body}
            onChange={(e) => setBody(e.target.value)}
            required
          />
          <div className="flex items-center gap-3">
            <button className={button} disabled={paste.isPending || !body.trim()}>
              Triage
            </button>
            {paste.isError && <span className="text-sm text-red-600">{paste.error.message}</span>}
          </div>
        </form>

        <div className={`${card} space-y-3`}>
          <h2 className="text-sm font-semibold">Upload CSV</h2>
          <p className="text-xs text-slate-500">
            Columns: <code>body</code> (required), <code>subject</code>, <code>external_id</code>.
            Rows with an existing external_id are skipped.
          </p>
          <input
            type="file"
            accept=".csv,text/csv"
            className="block text-sm"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          />
          <div className="flex items-center gap-3">
            <button
              className={button}
              disabled={!file || upload.isPending}
              onClick={() => file && upload.mutate({ workspace, file })}
            >
              {upload.isPending ? "Uploading…" : "Upload and triage"}
            </button>
            {upload.data && (
              <span className="text-sm text-slate-600">
                {upload.data.created} queued, {upload.data.duplicates} duplicates
              </span>
            )}
            {upload.isError && <span className="text-sm text-red-600">{upload.error.message}</span>}
          </div>

          <div className="border-t border-slate-100 pt-3">
            <h2 className="text-sm font-semibold">Knowledge base</h2>
            <p className="text-sm text-slate-600">
              {ws.kb.documents} articles · {ws.kb.chunks} chunks
              {ws.kb.last_indexed_at &&
                ` · indexed ${new Date(ws.kb.last_indexed_at).toLocaleString()}`}
            </p>
            <div className="mt-2 flex items-center gap-3">
              <button
                className={button}
                disabled={reindex.isPending}
                onClick={() => reindex.mutate()}
              >
                {reindex.isPending ? "Reindexing…" : "Reindex"}
              </button>
              {reindex.data && (
                <span className="text-sm text-slate-600">
                  {reindex.data.added} added, {reindex.data.updated} updated,{" "}
                  {reindex.data.removed} removed, {reindex.data.unchanged} unchanged
                </span>
              )}
            </div>
          </div>
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <div className={card}>
          <h2 className="mb-2 text-sm font-semibold">Categories</h2>
          <div className="flex flex-wrap gap-1.5">
            {ws.categories.map((c) => (
              <span key={c} className="rounded-full bg-slate-100 px-2 py-0.5 text-xs">
                {c}
                {cfg.skip_draft_categories.includes(c) && " (no draft)"}
              </span>
            ))}
          </div>
          <h2 className="mb-1 mt-4 text-sm font-semibold">Priority rubric</h2>
          <dl className="space-y-1 text-sm">
            {Object.entries(cfg.priority_rubric).map(([p, d]) => (
              <div key={p}>
                <dt className="inline font-medium">{p}: </dt>
                <dd className="inline text-slate-600">{d}</dd>
              </div>
            ))}
          </dl>
          <h2 className="mb-1 mt-4 text-sm font-semibold">Tone</h2>
          <p className="text-sm text-slate-600">{cfg.tone.style}</p>
        </div>

        <div className={card}>
          <h2 className="mb-2 text-sm font-semibold">Escalation rules (deterministic)</h2>
          <ul className="space-y-1.5 text-sm text-slate-700">
            <li>Keywords: {cfg.escalation.always_escalate_keywords.join(", ")}</li>
            <li>Risk flags: {cfg.escalation.escalate_on_risk_flags.join(", ")}</li>
            <li>Confidence below {Math.round(cfg.escalation.min_confidence * 100)}%</li>
            <li>Sentiment: {cfg.escalation.escalate_on_sentiment.join(", ")}</li>
            <li>No grounded answer: {cfg.escalation.escalate_if_no_grounding ? "yes" : "no"}</li>
            <li>
              Citation violation: {cfg.escalation.escalate_on_citation_violation ? "yes" : "no"}
            </li>
          </ul>
          <p className="mt-3 text-xs text-slate-500">
            Retrieval top-{cfg.kb.top_k} · few-shot corrections top-{cfg.corrections.top_k} · edit{" "}
            <code>workspaces/{ws.name}/workspace.yaml</code> to change.
          </p>
        </div>
      </div>
    </div>
  );
}
