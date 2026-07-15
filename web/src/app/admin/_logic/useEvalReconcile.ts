import { useState } from "react";
import { postJSON } from "../../../lib/api";
import type { EvalRunSummary } from "../../../lib/types";

// Manual stopgap for a run stuck in RUNNING (POST
// /admin/evals/runs/{run_id}/reconcile) — resubmits whatever cases are still
// missing a result. Surfaced as a per-row action in EvalCaseDrawer's run
// history table so an admin can unstick a run without a CLI/psql detour.
export function useEvalReconcile() {
  const [reconcilingId, setReconcilingId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function reconcile(runId: string): Promise<boolean> {
    setReconcilingId(runId);
    setError(null);
    try {
      await postJSON<EvalRunSummary>(`/admin/evals/runs/${runId}/reconcile`, {});
      return true;
    } catch (err) {
      setError(String(err));
      return false;
    } finally {
      setReconcilingId(null);
    }
  }

  return { reconcilingId, error, reconcile };
}
