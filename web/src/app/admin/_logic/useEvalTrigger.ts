import { useState } from "react";
import { postJSON } from "../../../lib/api";
import type { EvalRunSummary, TriggerEvalRunRequest } from "../../../lib/types";

// Triggers an eval run (POST /admin/evals/runs — runs in the background,
// returns immediately with status RUNNING). The test-case-first Evaluate
// list (useEvalCaseStatuses) is what shows the outcome, so this hook only
// owns the trigger action itself.
export function useEvalTrigger() {
  const [triggering, setTriggering] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function trigger(body: TriggerEvalRunRequest): Promise<boolean> {
    setTriggering(true);
    setError(null);
    try {
      await postJSON<EvalRunSummary>("/admin/evals/runs", body);
      return true;
    } catch (err) {
      setError(String(err));
      return false;
    } finally {
      setTriggering(false);
    }
  }

  return { triggering, error, trigger };
}
