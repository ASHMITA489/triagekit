// Selected workspace, shared by all pages and remembered across reloads.
import { createContext, type ReactNode, useContext, useEffect, useState } from "react";
import { useWorkspaces, type WorkspaceSummary } from "./api/client";

const KEY = "triagekit.workspace";

type Ctx = {
  workspace: string;
  setWorkspace: (name: string) => void;
  current?: WorkspaceSummary;
  all: WorkspaceSummary[];
};

const WorkspaceContext = createContext<Ctx | null>(null);

function stored(): string {
  try {
    return localStorage.getItem(KEY) ?? "";
  } catch {
    return "";
  }
}

export function WorkspaceProvider({ children }: { children: ReactNode }) {
  const { data = [] } = useWorkspaces();
  const [workspace, setWorkspaceState] = useState(stored);

  useEffect(() => {
    if (data.length && !data.some((w) => w.name === workspace)) setWorkspaceState(data[0].name);
  }, [data, workspace]);

  const setWorkspace = (name: string) => {
    setWorkspaceState(name);
    try {
      localStorage.setItem(KEY, name);
    } catch {
      /* private mode: selection just isn't remembered */
    }
  };

  return (
    <WorkspaceContext.Provider
      value={{ workspace, setWorkspace, all: data, current: data.find((w) => w.name === workspace) }}
    >
      {children}
    </WorkspaceContext.Provider>
  );
}

export function useWorkspaceContext(): Ctx {
  const ctx = useContext(WorkspaceContext);
  if (!ctx) throw new Error("useWorkspaceContext outside WorkspaceProvider");
  return ctx;
}
