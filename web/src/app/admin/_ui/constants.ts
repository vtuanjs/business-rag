import type { EscalationStatus } from "../../../lib/types";

// The escalation review lifecycle (mirrors storages EscalationStatus) plus a
// per-status AntD Tag colour, shared by the list and detail views.
export const STATUS_OPTIONS: { value: EscalationStatus; label: string }[] = [
  { value: "NEW", label: "New" },
  { value: "IN_PROGRESS", label: "In progress" },
  { value: "QA", label: "QA" },
  { value: "DONE", label: "Done" },
  { value: "SKIPPED", label: "Skipped" },
];

export const STATUS_COLORS: Record<EscalationStatus, string> = {
  NEW: "blue",
  IN_PROGRESS: "gold",
  QA: "purple",
  DONE: "green",
  SKIPPED: "default",
};
