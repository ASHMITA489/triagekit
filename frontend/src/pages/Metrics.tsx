import { useMetrics } from "../api/client";
import { MetricCard } from "../components/MetricCard";
import { useWorkspaceContext } from "../workspace";

// Shapes of eval run records in results.json (written by the Python eval scripts).
type TargetMetrics = { n: number; accuracy: number; macro_f1: number };
type Rate = number | null;
type OfflineRun = {
  predictor: string;
  n_test?: number;
  timestamp: string;
  targets?: Record<string, TargetMetrics>;
  retrieval?: { k: number; recall_at_k: Rate; mrr: Rate };
  pipeline?: {
    n: number;
    grounded_rate: Rate;
    source_hit_rate: Rate;
    abstain_rate: Rate;
    citation_ok_rate: Rate;
    answerable_n: number;
    unanswerable_n: number;
    risk_escalation: { precision: Rate; recall: Rate };
    escalation: { precision: Rate; recall: Rate };
    tokens_per_ticket: number;
    provider_label: string;
  };
  feedback_gain?: {
    k: number;
    by_target: Record<string, { zero_shot_accuracy: number; few_shot_accuracy: number; accuracy_delta: number }>;
  };
};

const TARGETS = ["category", "priority", "sentiment"];
const ORDER = ["tfidf", "embed", "llm"];
const pct = (v: Rate | undefined) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);

export default function Metrics() {
  const { workspace } = useWorkspaceContext();
  const { data, isLoading, error } = useMetrics(workspace);
  if (isLoading) return <p className="text-sm text-slate-500">Loading…</p>;
  if (error || !data) return <p className="text-sm text-red-600">{error?.message}</p>;

  const runs = Object.values(data.offline) as OfflineRun[];
  const classifiers = runs
    .filter((r) => r.targets)
    .sort((a, b) => {
      const ia = ORDER.indexOf(a.predictor), ib = ORDER.indexOf(b.predictor);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || a.predictor.localeCompare(b.predictor);
    });
  const pipeline = runs.find((r) => r.pipeline);
  const gain = runs.find((r) => r.feedback_gain)?.feedback_gain;
  const live = data.live;

  return (
    <div className="space-y-8">
      <section className="space-y-3">
        <div>
          <h1 className="text-xl font-semibold">Offline evaluation</h1>
          <p className="text-sm text-slate-500">
            Labeled synthetic test split, from <code>eval/results/results.json</code>. Separate from
            live agent feedback below.
          </p>
        </div>

        <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
          <table className="w-full text-sm">
            <thead className="border-b border-slate-200 bg-slate-50 text-xs uppercase text-slate-500">
              <tr>
                <th className="px-3 py-2 text-left">Classifier</th>
                {TARGETS.map((t) => (
                  <th key={t} className="px-3 py-2 text-right">
                    {t} acc / F1
                  </th>
                ))}
                <th className="px-3 py-2 text-right">N test</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {classifiers.map((r) => (
                <tr key={r.predictor} className={r.predictor === "llm" ? "font-medium" : ""}>
                  <td className="px-3 py-2">{r.predictor}</td>
                  {TARGETS.map((t) => {
                    const m = r.targets?.[t];
                    return (
                      <td key={t} className="px-3 py-2 text-right tabular-nums">
                        {m ? `${pct(m.accuracy)} / ${m.macro_f1.toFixed(3)}` : "—"}
                      </td>
                    );
                  })}
                  <td className="px-3 py-2 text-right tabular-nums">
                    {r.targets?.category?.n ?? r.n_test ?? "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {pipeline?.pipeline && pipeline.retrieval && (
          <>
            <h2 className="pt-2 text-sm font-semibold">
              Grounded drafts and escalation ({pipeline.pipeline.provider_label})
            </h2>
            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              <MetricCard
                label={`Retrieval recall@${pipeline.retrieval.k}`}
                value={pipeline.retrieval.recall_at_k}
                hint="Expected article among retrieved chunks"
              />
              <MetricCard
                label="Grounded (answerable)"
                value={pipeline.pipeline.grounded_rate}
                hint={`n=${pipeline.pipeline.answerable_n}; right source cited ${pct(pipeline.pipeline.source_hit_rate)}`}
              />
              <MetricCard
                label="Abstained (unanswerable)"
                value={pipeline.pipeline.abstain_rate}
                hint={`n=${pipeline.pipeline.unanswerable_n}; hallucination check`}
              />
              <MetricCard
                label="Citations valid"
                value={pipeline.pipeline.citation_ok_rate}
                hint="Cited only retrieved chunks"
              />
              <MetricCard
                label="Risk escalation precision"
                value={pipeline.pipeline.risk_escalation.precision}
                hint={`recall ${pct(pipeline.pipeline.risk_escalation.recall)}`}
              />
              <MetricCard
                label="All escalation precision"
                value={pipeline.pipeline.escalation.precision}
                hint="Includes 'no grounded answer' escalations (by design)"
              />
              <MetricCard
                label="Tokens per ticket"
                value={pipeline.pipeline.tokens_per_ticket}
                format="num"
                hint="Classify + draft; $0 on free tiers"
              />
            </div>
          </>
        )}

        {gain && (
          <>
            <h2 className="pt-2 text-sm font-semibold">
              Feedback gain (k={gain.k} similar corrections from the train split)
            </h2>
            <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
              {TARGETS.map((t) => {
                const g = gain.by_target[t];
                if (!g) return null;
                const sign = g.accuracy_delta > 0 ? "+" : "";
                return (
                  <MetricCard
                    key={t}
                    label={`${t}: few-shot accuracy`}
                    value={g.few_shot_accuracy}
                    hint={`zero-shot ${pct(g.zero_shot_accuracy)} · change ${sign}${(g.accuracy_delta * 100).toFixed(1)} pts`}
                  />
                );
              })}
            </div>
          </>
        )}
      </section>

      <section className="space-y-3">
        <div>
          <h1 className="text-xl font-semibold">Live (agent feedback)</h1>
          <p className="text-sm text-slate-500">
            From tickets triaged in this app and agents' corrections. {live.feedback_count} reviewed of{" "}
            {live.triaged} triaged{live.queue_pending ? ` · ${live.queue_pending} in queue` : ""}.
          </p>
        </div>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <MetricCard label="Agreement" value={live.agreement_rate} hint="Reviewed predictions marked correct" />
          <MetricCard label="Category agreement" value={live.category_agreement_rate} />
          <MetricCard label="Priority agreement" value={live.priority_agreement_rate} />
          <MetricCard label="Reply acceptance" value={live.reply_acceptance_rate} hint="Drafts used, edited or not" />
          <MetricCard label="Mean edit distance" value={live.mean_edit_distance} format="num" hint="0 = sent unchanged, 1 = rewritten" />
          <MetricCard label="Escalation rate" value={live.escalation_rate} />
          <MetricCard label="No grounded answer" value={live.no_grounded_answer_rate} hint="Of drafted tickets" />
          <MetricCard label="Tokens per ticket" value={live.tokens_per_ticket} format="num" />
        </div>
        {Object.keys(live.escalation_reasons).length > 0 && (
          <p className="text-xs text-slate-500">
            Escalation reasons:{" "}
            {Object.entries(live.escalation_reasons)
              .map(([k, v]) => `${k} ${v}`)
              .join(" · ")}
            {Object.keys(live.providers).length > 0 &&
              ` · answered by ${Object.entries(live.providers).map(([k, v]) => `${k} ${v}`).join(", ")}`}
          </p>
        )}
      </section>
    </div>
  );
}
