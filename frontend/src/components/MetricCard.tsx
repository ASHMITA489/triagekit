export function MetricCard({
  label,
  value,
  hint,
  format = "pct",
}: {
  label: string;
  value: number | null | undefined;
  hint?: string;
  format?: "pct" | "num" | "ms";
}) {
  const shown =
    value == null
      ? "—"
      : format === "pct"
        ? `${(value * 100).toFixed(1)}%`
        : format === "ms"
          ? `${(value / 1000).toFixed(1)} s`
          : value.toLocaleString();
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4">
      <div className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</div>
      <div className="mt-1 text-2xl font-semibold tabular-nums">{shown}</div>
      {hint && <div className="mt-1 text-xs text-slate-500">{hint}</div>}
    </div>
  );
}
