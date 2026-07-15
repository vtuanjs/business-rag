import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { PromptDetail, PromptSummary, PromptVersionSummary } from "../../../lib/types";

// Loads the synced prompt catalog (`just sync-prompts`) for the Prompts tab.
// Read-only: data/prompts/*.yaml stays the runtime source of truth (ADR 0009).
export function usePrompts() {
  const [prompts, setPrompts] = useState<PromptSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setPrompts(await getJSON<PromptSummary[]>("/admin/prompts"));
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  return { prompts, loading, error, reload: load };
}

export function usePromptDetail(name: string | null) {
  const [detail, setDetail] = useState<PromptDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (name === null) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    getJSON<PromptDetail>(`/admin/prompts/${name}`)
      .then((result) => {
        if (!cancelled) setDetail(result);
      })
      .catch((err) => {
        if (!cancelled) setError(String(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [name]);

  return { detail, loading, error };
}

// Loads a prompt's archived versions (`SyncedPromptVersion`, created when a
// content-changing `just sync-prompts` overwrites the live row) — newest
// first, same list-drives-drawer shape as the prompt detail itself.
export function usePromptVersions(name: string | null) {
  const [versions, setVersions] = useState<PromptVersionSummary[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (name === null) {
      setVersions([]);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    getJSON<PromptVersionSummary[]>(`/admin/prompts/${name}/versions`)
      .then((result) => {
        if (!cancelled) setVersions(result);
      })
      .catch((err) => {
        if (!cancelled) setError(String(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [name]);

  return { versions, loading, error };
}
