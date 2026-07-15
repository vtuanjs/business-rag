import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { ToolDomainDetail, ToolDomainSummary } from "../../../lib/types";

// Loads the synced tool-domain catalog (`just sync-tools`) for the Tool
// domains tab. Read-only: tools.TOOL_DOMAIN_DESCRIPTIONS stays the runtime
// source of truth. Small (one row per ToolDomain), so no pagination.
export function useToolDomains() {
  const [domains, setDomains] = useState<ToolDomainSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setDomains(await getJSON<ToolDomainSummary[]>("/admin/tool-domains"));
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  return { domains, loading, error, reload: load };
}

export function useToolDomainDetail(domainId: string | null) {
  const [detail, setDetail] = useState<ToolDomainDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (domainId === null) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    getJSON<ToolDomainDetail>(`/admin/tool-domains/${domainId}`)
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
  }, [domainId]);

  return { detail, loading, error };
}
