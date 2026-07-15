import { useCallback, useEffect, useState } from "react";
import { getJSON, patchJSON } from "../../../lib/api";
import type { EscalationDetail, UpdateEscalationRequest } from "../../../lib/types";

// Loads one escalation for the detail page and exposes a save() that PATCHes
// name/status and swaps in the updated row (ai_tutor.api.admin).
export function useEscalationDetail(escalationId: string) {
  const [detail, setDetail] = useState<EscalationDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setDetail(await getJSON<EscalationDetail>(`/admin/escalations/${escalationId}`));
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, [escalationId]);

  useEffect(() => {
    load();
  }, [load]);

  async function save(update: UpdateEscalationRequest): Promise<boolean> {
    setSaving(true);
    setError(null);
    try {
      const updated = await patchJSON<EscalationDetail>(
        `/admin/escalations/${escalationId}`,
        update
      );
      setDetail(updated);
      return true;
    } catch (err) {
      setError(String(err));
      return false;
    } finally {
      setSaving(false);
    }
  }

  return { detail, loading, error, saving, save };
}
