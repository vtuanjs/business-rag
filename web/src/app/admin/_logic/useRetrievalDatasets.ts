import { useCallback, useEffect, useState } from "react";
import { downloadFile, getJSON, postFormData, sendNoContent } from "../../../lib/api";
import type {
  RetrievalDatasetImportResponse,
  RetrievalEvalCaseSummary,
  RetrievalEvalSuiteSummary,
} from "../../../lib/types";

// Loads the admin-imported retrieval datasets (labelled query -> relevant-chunk
// sets) backing the Retrieval eval tab's dataset picker, plus the import/export/
// delete actions. Unlike the answer-quality datasets there's no code-sourced
// suite here — every retrieval dataset is imported (api.admin's
// /admin/retrieval-datasets/*).
export function useRetrievalDatasets() {
  const [datasets, setDatasets] = useState<RetrievalEvalSuiteSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setDatasets(await getJSON<RetrievalEvalSuiteSummary[]>("/admin/retrieval-datasets"));
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  return { datasets, loading, error, reload: load };
}

export async function importRetrievalDataset(
  name: string,
  file: File,
  description?: string,
): Promise<RetrievalDatasetImportResponse> {
  const formData = new FormData();
  formData.append("name", name);
  if (description) formData.append("description", description);
  formData.append("file", file);
  return postFormData<RetrievalDatasetImportResponse>(
    "/admin/retrieval-datasets/import",
    formData,
  );
}

export async function fetchRetrievalDatasetCases(
  suiteId: string,
): Promise<RetrievalEvalCaseSummary[]> {
  return getJSON<RetrievalEvalCaseSummary[]>(`/admin/retrieval-datasets/${suiteId}/cases`);
}

export async function exportRetrievalDataset(
  suiteId: string,
  name: string,
  format: "yaml" | "csv" | "json",
): Promise<void> {
  return downloadFile(
    `/admin/retrieval-datasets/${suiteId}/export?format=${format}`,
    `${name}.${format}`,
  );
}

export async function deleteRetrievalDataset(suiteId: string): Promise<void> {
  return sendNoContent(`/admin/retrieval-datasets/${suiteId}`, "DELETE");
}
