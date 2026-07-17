import { useState } from "react";
import { postJSON } from "../../../lib/api";
import type {
  RetrievalEvalRunSummary,
  TriggerRetrievalEvalRunRequest,
} from "../../../lib/types";

// Triggers a retrieval eval run (POST /admin/retrieval-evals/runs — one
// background Celery task for the whole run, returns immediately as RUNNING).
// The Runs list (useRetrievalEvalRuns) is what shows the outcome, so this hook
// only owns the trigger action. Returns the created run so the caller can
// deep-link straight to it.
export function useRetrievalEvalTrigger() {
  const [triggering, setTriggering] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function trigger(
    body: TriggerRetrievalEvalRunRequest,
  ): Promise<RetrievalEvalRunSummary | null> {
    setTriggering(true);
    setError(null);
    try {
      return await postJSON<RetrievalEvalRunSummary>("/admin/retrieval-evals/runs", body);
    } catch (err) {
      setError(String(err));
      return null;
    } finally {
      setTriggering(false);
    }
  }

  return { triggering, error, trigger };
}
