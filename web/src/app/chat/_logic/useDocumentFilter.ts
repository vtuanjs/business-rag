import { useCallback, useEffect, useRef, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { DocumentPage, DocumentResponse } from "../../../lib/types";

// Backs the chat header's "Document" dropdown (ChatGPT-style model picker,
// but for scoping search_documents to one or more documents). Lists every
// document the caller can see (GET /documents, same auth scope as upload);
// only READY documents are selectable since a PENDING/PROCESSING/FAILED one
// has no retrievable chunks yet.
const DOCUMENT_LIST_LIMIT = 100;

// Selection is scoped per thread and localStorage-persisted — unlike
// useChatThreads' sessionStorage-persisted threadId pointer, this should
// survive closing the tab/browser entirely, not just a reload. Otherwise the
// filter picked for one conversation would silently leak into every other
// thread the user switches to.
const SELECTION_STORAGE_KEY = "chatDocumentSelections";

type SelectionMap = Record<string, string[]>;

function readSelections(): SelectionMap {
  try {
    const raw = localStorage.getItem(SELECTION_STORAGE_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
}

function writeSelections(map: SelectionMap) {
  try {
    localStorage.setItem(SELECTION_STORAGE_KEY, JSON.stringify(map));
  } catch {
    // localStorage unavailable (private mode, quota) — selection just won't survive a reload
  }
}

// `threadId` is the currently active thread (null for an unsent new chat,
// same convention as useChatThreads).
export function useDocumentFilter(threadId: string | null) {
  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [selectedDocumentIds, setSelectedDocumentIdsState] = useState<string[]>(() =>
    threadId ? (readSelections()[threadId] ?? []) : []
  );
  const [loading, setLoading] = useState(false);
  const prevThreadIdRef = useRef(threadId);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const page = await getJSON<DocumentPage>(`/documents?limit=${DOCUMENT_LIST_LIMIT}&offset=0`);
      setDocuments(page.items);
    } catch {
      // A failed fetch just leaves the dropdown empty — chat still works unscoped.
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  useEffect(() => {
    const prevThreadId = prevThreadIdRef.current;
    prevThreadIdRef.current = threadId;
    if (prevThreadId === threadId) return;
    if (prevThreadId === null && threadId !== null) {
      // The new chat just in progress got assigned its real thread id (the
      // `thread` SSE event, on the first turn) — keep whatever was selected
      // while composing rather than resetting it, and persist it under the
      // id it's now tied to.
      const selections = readSelections();
      selections[threadId] = selectedDocumentIds;
      writeSelections(selections);
      return;
    }
    // Switched to a different existing thread (sidebar), or started a fresh
    // chat (threadId -> null, "New chat"/thread deleted): load that thread's
    // own stored selection, defaulting to none.
    setSelectedDocumentIdsState(threadId ? (readSelections()[threadId] ?? []) : []);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [threadId]);

  function setSelectedDocumentIds(ids: string[]) {
    setSelectedDocumentIdsState(ids);
    if (threadId) {
      const selections = readSelections();
      selections[threadId] = ids;
      writeSelections(selections);
    }
  }

  return { documents, selectedDocumentIds, setSelectedDocumentIds, loading, refresh };
}
