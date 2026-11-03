import type { Source } from "../api/client";

export function SourceCard({ source }: { source: Source }) {
  return (
    <div
      className={`rounded-md border p-3 text-sm ${
        source.used ? "border-emerald-300 bg-emerald-50/50" : "border-slate-200 bg-white"
      }`}
    >
      <div className="mb-1 flex items-start justify-between gap-2">
        <div className="font-medium text-slate-800">
          {source.title}
          {source.heading && <span className="text-slate-500"> — {source.heading}</span>}
        </div>
        {source.used && (
          <span className="shrink-0 rounded-full bg-emerald-600 px-2 py-0.5 text-xs font-medium text-white">
            cited
          </span>
        )}
      </div>
      <p className="whitespace-pre-line text-slate-600">{source.text}</p>
      <div className="mt-1 break-all font-mono text-xs text-slate-400">
        {source.chunk_id} ·{" "}
        {/^https?:\/\//.test(source.source) ? (
          <a
            href={source.source}
            target="_blank"
            rel="noopener noreferrer"
            className="text-sky-700 underline hover:text-sky-900"
          >
            {source.source}
          </a>
        ) : (
          source.source
        )}
      </div>
    </div>
  );
}
