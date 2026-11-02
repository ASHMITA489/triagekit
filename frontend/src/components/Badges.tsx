import type { Priority, Status } from "../api/client";

const base = "inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium whitespace-nowrap";

export function CategoryBadge({ category }: { category?: string | null }) {
  if (!category) return <span className="text-xs text-slate-400">—</span>;
  return <span className={`${base} bg-slate-100 text-slate-700`}>{category}</span>;
}

const PRIORITY: Record<Priority, string> = {
  urgent: "bg-red-100 text-red-800",
  high: "bg-orange-100 text-orange-800",
  medium: "bg-amber-50 text-amber-800",
  low: "bg-slate-100 text-slate-600",
};

export function PriorityBadge({ priority }: { priority?: Priority | null }) {
  if (!priority) return <span className="text-xs text-slate-400">—</span>;
  return <span className={`${base} ${PRIORITY[priority]}`}>{priority}</span>;
}

const SENTIMENT: Record<string, string> = {
  angry: "text-red-700",
  negative: "text-orange-700",
  neutral: "text-slate-500",
  positive: "text-emerald-700",
};

export function SentimentLabel({ sentiment }: { sentiment?: string | null }) {
  if (!sentiment) return <span className="text-xs text-slate-400">—</span>;
  return <span className={`text-xs font-medium ${SENTIMENT[sentiment] ?? ""}`}>{sentiment}</span>;
}

export function EscalationBadge({ escalated }: { escalated?: boolean | null }) {
  if (escalated == null) return null;
  return escalated ? (
    <span className={`${base} bg-red-600 text-white`}>escalate</span>
  ) : (
    <span className={`${base} bg-emerald-50 text-emerald-700`}>ok</span>
  );
}

const STATUS: Record<Status, string> = {
  new: "bg-sky-50 text-sky-700",
  processing: "bg-sky-100 text-sky-800 animate-pulse",
  triaged: "bg-emerald-50 text-emerald-700",
  failed: "bg-red-100 text-red-800",
};

export function StatusBadge({ status }: { status: Status }) {
  return <span className={`${base} ${STATUS[status]}`}>{status}</span>;
}

export function ConfidenceBar({ value }: { value?: number | null }) {
  if (value == null) return <span className="text-xs text-slate-400">—</span>;
  const pct = Math.round(value * 100);
  const color = value < 0.6 ? "bg-red-500" : value < 0.8 ? "bg-amber-500" : "bg-emerald-500";
  return (
    <span className="inline-flex items-center gap-1.5" title={`confidence ${pct}%`}>
      <span className="h-1.5 w-12 rounded-full bg-slate-200">
        <span className={`block h-1.5 rounded-full ${color}`} style={{ width: `${pct}%` }} />
      </span>
      <span className="text-xs tabular-nums text-slate-600">{pct}%</span>
    </span>
  );
}
