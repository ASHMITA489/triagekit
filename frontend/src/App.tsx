import { NavLink, Route, Routes } from "react-router-dom";
import Inbox from "./pages/Inbox";
import Metrics from "./pages/Metrics";
import TicketDetail from "./pages/TicketDetail";
import Workspace from "./pages/Workspace";
import { useWorkspaceContext } from "./workspace";

const navClass = ({ isActive }: { isActive: boolean }) =>
  `rounded-md px-3 py-1.5 text-sm font-medium ${
    isActive ? "bg-slate-900 text-white" : "text-slate-600 hover:bg-slate-200"
  }`;

export default function App() {
  const { workspace, setWorkspace, all } = useWorkspaceContext();
  return (
    <div className="min-h-screen">
      <div className="bg-amber-100 px-4 py-1 text-center text-xs text-amber-900">
        Unaffiliated demo · synthetic data · free open models. Drafts are never sent automatically.
      </div>
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-4 px-4 py-3">
          <span className="text-lg font-semibold tracking-tight">TriageKit</span>
          <nav className="flex gap-1">
            <NavLink to="/" end className={navClass}>
              Inbox
            </NavLink>
            <NavLink to="/metrics" className={navClass}>
              Metrics
            </NavLink>
            <NavLink to="/workspace" className={navClass}>
              Workspace
            </NavLink>
          </nav>
          <div className="ml-auto flex items-center gap-2 text-sm">
            <label htmlFor="ws" className="text-slate-500">
              Workspace
            </label>
            <select
              id="ws"
              className="rounded-md border border-slate-300 bg-white px-2 py-1.5"
              value={workspace}
              onChange={(e) => setWorkspace(e.target.value)}
            >
              {all.map((w) => (
                <option key={w.name} value={w.name}>
                  {w.product_name || w.name}
                </option>
              ))}
            </select>
          </div>
        </div>
      </header>
      <main className="mx-auto max-w-7xl px-4 py-6">
        <Routes>
          <Route path="/" element={<Inbox />} />
          <Route path="/tickets/:id" element={<TicketDetail />} />
          <Route path="/metrics" element={<Metrics />} />
          <Route path="/workspace" element={<Workspace />} />
          <Route path="*" element={<p className="text-slate-500">Page not found.</p>} />
        </Routes>
      </main>
    </div>
  );
}
