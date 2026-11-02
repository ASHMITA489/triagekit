import { useState } from "react";
import { type TicketFilters, useTickets } from "../api/client";
import { Filters } from "../components/Filters";
import { TicketTable } from "../components/TicketTable";
import { useWorkspaceContext } from "../workspace";

export default function Inbox() {
  const { workspace, current } = useWorkspaceContext();
  const [filters, setFilters] = useState<TicketFilters>({});
  const { data, isLoading, error } = useTickets(workspace, filters);
  const busy = data?.items.filter((t) => t.status === "new" || t.status === "processing").length;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">Inbox</h1>
          <p className="text-sm text-slate-500">
            {data ? `${data.total} tickets` : " "}
            {busy ? ` · ${busy} being triaged…` : ""}
          </p>
        </div>
        <Filters categories={current?.categories ?? []} value={filters} onChange={setFilters} />
      </div>
      {error && <p className="text-sm text-red-600">{error.message}</p>}
      {isLoading ? (
        <p className="text-sm text-slate-500">Loading…</p>
      ) : (
        <TicketTable tickets={data?.items ?? []} />
      )}
    </div>
  );
}
