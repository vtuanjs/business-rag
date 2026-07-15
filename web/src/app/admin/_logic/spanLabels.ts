import { useTranslation } from "react-i18next";

// Tag colors for the enum-valued `kind`/`outcome` columns shown across the
// Spans tab / SessionDrawer / SpanDrawer / thread pages. Colors aren't
// translated text, so they stay a plain lookup; the label *text* comes from
// `src/i18n/locales/*.json` via the hooks below so it can vary per locale.

export const SPAN_KIND_COLORS: Record<string, string> = {
  GATEWAY_CALL: "geekblue",
  MODEL_ATTEMPT: "blue",
  FLOW_METHOD: "purple",
  TOOL: "gold",
  TOOL_DOMAIN: "orange",
  KV_CACHE_HIT: "green",
  SEMANTIC_CACHE_HIT: "cyan",
  AI_TOOL_DOMAIN_EXEMPLARS: "magenta",
  AI_TOOL_EXEMPLARS: "volcano",
  FEW_SHOT_EXEMPLARS: "lime",
  CHAT: "purple",
  HINT: "purple",
  SOLUTION: "purple",
  ROUTING: "orange",
  SUMMARY: "geekblue",
  ESCALATION: "red",
  JUDGE: "gold",
};

// Session `kind` (`TraceSessionKind`) — CHAT/HINT/SOLUTION/EVAL — reuses the
// same `admin.spanKind.*` label keys and its own color set (session tags
// read at a coarser grain than span kinds, so kept separate from
// `SPAN_KIND_COLORS`).
export const SESSION_KIND_COLORS: Record<string, string> = {
  CHAT: "blue",
  HINT: "gold",
  SOLUTION: "purple",
  EVAL: "green",
};

export function useSpanKindLabel() {
  const { t } = useTranslation();
  return (kind: string) => t(`admin.spanKind.${kind}`, { defaultValue: kind });
}

export function useOutcomeLabel() {
  const { t } = useTranslation();
  return (outcome: string) =>
    t(`admin.outcome.${outcome}`, {
      defaultValue: outcome.charAt(0).toUpperCase() + outcome.slice(1),
    });
}
