import type { Priority, Status, TicketFilters } from "../api/client";

const PRIORITIES: Priority[] = ["urgent", "high", "medium", "low"];
const STATUSES: Status[] = ["new", "processing", "triaged", "failed"];

const select =
  "rounded-md border border-slate-300 bg-white px-2 py-1.5 text-sm focus:border-slate-500 focus:outline-none";

export function Filters({
  categories,
  value,
  onChange,
}: {
  categories: string[];
  value: TicketFilters;
  onChange: (f: TicketFilters) => void;
}) {
  const set = (patch: Partial<TicketFilters>) => onChange({ ...value, ...patch });
  const active = Object.values(value).some((v) => v !== undefined);
  return (
    <div className="flex flex-wrap items-center gap-2">
      <select
        className={select}
        value={value.category ?? ""}
        onChange={(e) => set({ category: e.target.value || undefined })}
      >
        <option value="">All categories</option>
        {categories.map((c) => (
          <option key={c}>{c}</option>
        ))}
      </select>
      <select
        className={select}
        value={value.priority ?? ""}
        onChange={(e) => set({ priority: (e.target.value || undefined) as Priority | undefined })}
      >
        <option value="">All priorities</option>
        {PRIORITIES.map((p) => (
          <option key={p}>{p}</option>
        ))}
      </select>
      <select
        className={select}
        value={value.status ?? ""}
        onChange={(e) => set({ status: (e.target.value || undefined) as Status | undefined })}
      >
        <option value="">Any status</option>
        {STATUSES.map((s) => (
          <option key={s}>{s}</option>
        ))}
      </select>
      <select
        className={select}
        value={value.escalated === undefined ? "" : String(value.escalated)}
        onChange={(e) =>
          set({ escalated: e.target.value === "" ? undefined : e.target.value === "true" })
        }
      >
        <option value="">Escalated or not</option>
        <option value="true">Escalated</option>
        <option value="false">Not escalated</option>
      </select>
      <label className="flex items-center gap-1.5 text-sm text-slate-600">
        <input
          type="checkbox"
          checked={value.max_confidence !== undefined}
          onChange={(e) => set({ max_confidence: e.target.checked ? 0.6 : undefined })}
        />
        Low confidence (&lt; 60%)
      </label>
      {active && (
        <button className="text-sm text-slate-500 underline" onClick={() => onChange({})}>
          Clear
        </button>
      )}
    </div>
  );
}
