import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { useReprocess, useTicket } from "../api/client";
import {
  CategoryBadge,
  ConfidenceBar,
  EscalationBadge,
  PriorityBadge,
  SentimentLabel,
  StatusBadge,
} from "../components/Badges";
import { DraftEditor } from "../components/DraftEditor";
import { FeedbackPanel } from "../components/FeedbackPanel";
import { SourceCard } from "../components/SourceCard";
import { useWorkspaceContext } from "../workspace";

export default function TicketDetail() {
  const id = Number(useParams().id);
  const { data: t, isLoading, error } = useTicket(id);
  const reprocess = useReprocess(id);
  const { current } = useWorkspaceContext();
  const [edited, setEdited] = useState<string | null>(null);

  if (isLoading) return <p className="text-sm text-slate-500">Loading…</p>;
  if (error || !t) return <p className="text-sm text-red-600">{error?.message ?? "Not found"}</p>;
  const p = t.prediction;
  const busy = t.status === "new" || t.status === "processing";

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <Link to="/" className="text-sm text-slate-500 hover:underline">
          ← Inbox
        </Link>
        <h1 className="text-xl font-semibold">{t.subject || "(no subject)"}</h1>
        <StatusBadge status={t.status} />
        <button
          className="ml-auto rounded-md border border-slate-300 px-3 py-1.5 text-sm hover:bg-slate-100 disabled:opacity-50"
          disabled={busy || reprocess.isPending}
          onClick={() => reprocess.mutate()}
        >
          Reprocess
        </button>
      </div>

      <div className="grid gap-4 lg:grid-cols-5">
        {/* Left: the ticket and the AI's reading of it */}
        <section className="space-y-4 lg:col-span-2">
          <div className="rounded-lg border border-slate-200 bg-white p-4">
            <div className="mb-2 flex items-center justify-between text-xs text-slate-500">
              <span>
                {t.source} · {t.external_id}
              </span>
              <span>{new Date(t.created_at).toLocaleString()}</span>
            </div>
            <p className="whitespace-pre-line text-sm">{t.body}</p>
            {Object.keys(t.pii_counts).length > 0 && (
              <p className="mt-3 text-xs text-slate-500">
                PII masked before storage and model calls:{" "}
                {Object.entries(t.pii_counts)
                  .map(([k, v]) => `${v} ${k}`)
                  .join(", ")}
              </p>
            )}
          </div>

          {p && (
            <div className="space-y-3 rounded-lg border border-slate-200 bg-white p-4">
              <h3 className="text-sm font-semibold">Triage</h3>
              <dl className="grid grid-cols-[auto_1fr] items-center gap-x-4 gap-y-2 text-sm">
                <dt className="text-slate-500">Category</dt>
                <dd><CategoryBadge category={p.category} /></dd>
                <dt className="text-slate-500">Priority</dt>
                <dd><PriorityBadge priority={p.priority} /></dd>
                <dt className="text-slate-500">Sentiment</dt>
                <dd><SentimentLabel sentiment={p.sentiment} /></dd>
                <dt className="text-slate-500">Confidence</dt>
                <dd><ConfidenceBar value={p.confidence} /></dd>
                <dt className="text-slate-500">Risk flags</dt>
                <dd className="text-xs">{p.risk_flags.length ? p.risk_flags.join(", ") : "none"}</dd>
                <dt className="text-slate-500">Escalation</dt>
                <dd><EscalationBadge escalated={p.needs_escalation} /></dd>
              </dl>
              {p.escalation_reasons.length > 0 && (
                <ul className="space-y-1 rounded-md bg-red-50 p-3 text-sm text-red-900">
                  {p.escalation_reasons.map((r) => (
                    <li key={r.rule}>
                      <span className="font-mono text-xs text-red-700">{r.rule}</span> · {r.detail}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}

          {p && (
            <details className="rounded-lg border border-slate-200 bg-white p-4 text-xs text-slate-600">
              <summary className="cursor-pointer text-sm font-semibold text-slate-800">Trace</summary>
              <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1">
                <dt>Provider / model</dt>
                <dd className="font-mono">{p.provider} / {p.model}</dd>
                <dt>Prompts</dt>
                <dd className="font-mono">{p.classify_prompt_version}, {p.draft_prompt_version}</dd>
                <dt>Tokens in / out</dt>
                <dd>{p.tokens_in} / {p.tokens_out}</dd>
                <dt>Latency</dt>
                <dd>{(p.latency_ms / 1000).toFixed(1)} s (0 = cached)</dd>
                <dt>Few-shot from</dt>
                <dd>
                  {p.few_shot_ticket_ids.length
                    ? p.few_shot_ticket_ids.map((fid) => (
                        <Link key={fid} to={`/tickets/${fid}`} className="mr-2 underline">
                          #{fid}
                        </Link>
                      ))
                    : "no corrected tickets yet"}
                </dd>
                <dt>Predictions</dt>
                <dd>{t.prediction_count}</dd>
                {p.error && (
                  <>
                    <dt>Error</dt>
                    <dd className="text-red-700">{p.error}</dd>
                  </>
                )}
              </dl>
            </details>
          )}
        </section>

        {/* Right: draft, feedback and sources */}
        <section className="space-y-4 lg:col-span-3">
          {busy && (
            <div className="rounded-lg border border-sky-200 bg-sky-50 p-4 text-sm text-sky-800">
              Triaging… this page updates automatically.
            </div>
          )}
          {t.status === "failed" && (
            <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">
              Processing failed{t.error ? `: ${t.error}` : ""}. A human needs to handle this ticket.
            </div>
          )}
          {p && (
            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <h3 className="mb-2 text-sm font-semibold">Draft reply</h3>
              {p.draft_skipped ? (
                <p className="text-sm text-slate-500">
                  No draft for this category ({p.category ?? "unclassified"}).
                </p>
              ) : p.no_grounded_answer || !p.draft_reply ? (
                <p className="rounded-md bg-amber-50 p-3 text-sm text-amber-900">
                  The knowledge base doesn't answer this, so no draft was written. Reply manually.
                </p>
              ) : (
                <>
                  {p.citation_ok === false && (
                    <p className="mb-2 rounded-md bg-red-50 p-2 text-xs text-red-800">
                      The draft cited sources that were not retrieved. Check it carefully.
                    </p>
                  )}
                  <DraftEditor
                    draft={p.draft_reply}
                    onChange={(text) => setEdited(text === p.draft_reply ? null : text)}
                  />
                </>
              )}
            </div>
          )}
          {p && (
            <FeedbackPanel
              key={p.id}
              ticketId={t.id}
              prediction={p}
              categories={current?.categories ?? []}
              editedReply={edited}
              latest={t.feedback}
            />
          )}
          {p && p.sources.length > 0 && (
            <div className="space-y-2">
              <h3 className="text-sm font-semibold">Knowledge base sources</h3>
              {p.sources.map((s) => (
                <SourceCard key={s.chunk_id} source={s} />
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
