import { useNavigate } from "react-router-dom";
import type { TicketListItem } from "../api/client";
import {
  CategoryBadge,
  ConfidenceBar,
  EscalationBadge,
  PriorityBadge,
  SentimentLabel,
  StatusBadge,
} from "./Badges";

export function TicketTable({ tickets }: { tickets: TicketListItem[] }) {
  const navigate = useNavigate();
  if (tickets.length === 0) {
    return (
      <div className="rounded-lg border border-dashed border-slate-300 p-10 text-center text-sm text-slate-500">
        No tickets match. Add some on the Workspace page (CSV upload or paste).
      </div>
    );
  }
  return (
    <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
      <table className="w-full text-left text-sm">
        <thead className="border-b border-slate-200 bg-slate-50 text-xs uppercase tracking-wide text-slate-500">
          <tr>
            <th className="px-3 py-2">Ticket</th>
            <th className="px-3 py-2">Category</th>
            <th className="px-3 py-2">Priority</th>
            <th className="px-3 py-2">Sentiment</th>
            <th className="px-3 py-2">Confidence</th>
            <th className="px-3 py-2">Escalation</th>
            <th className="px-3 py-2">Status</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100">
          {tickets.map((t) => (
            <tr
              key={t.id}
              onClick={() => navigate(`/tickets/${t.id}`)}
              className="cursor-pointer hover:bg-slate-50"
            >
              <td className="max-w-md px-3 py-2">
                <div className="flex items-center gap-2">
                  <span className="truncate font-medium">{t.subject || "(no subject)"}</span>
                  {t.has_feedback && (
                    <span className="text-xs text-emerald-600" title="Reviewed by an agent">
                      ✓
                    </span>
                  )}
                </div>
                <div className="truncate text-xs text-slate-500">{t.snippet}</div>
              </td>
              <td className="px-3 py-2">
                <CategoryBadge category={t.category} />
              </td>
              <td className="px-3 py-2">
                <PriorityBadge priority={t.priority} />
              </td>
              <td className="px-3 py-2">
                <SentimentLabel sentiment={t.sentiment} />
              </td>
              <td className="px-3 py-2">
                <ConfidenceBar value={t.confidence} />
              </td>
              <td className="px-3 py-2">
                <EscalationBadge escalated={t.needs_escalation} />
              </td>
              <td className="px-3 py-2">
                <StatusBadge status={t.status} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
