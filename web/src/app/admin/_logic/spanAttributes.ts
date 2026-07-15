// `TraceSpan.attributes` (see `storages.postgres.models.TraceSpan`) is a
// flat bag of every OTel attribute a span carried, minus session/kind
// bookkeeping — `input`/`output` (`observability.otel.
// update_current_observation`), `metadata.<key>` entries (`update_current_
// span(metadata=...)`, stringified — including the literal "None" for a
// `None` value), plus anything else (`ai_gateway.tracing.OtelTracer`'s
// promoted columns already cover model/cost/tokens, so "anything else" is
// rare today). Split it once here so every drawer renders the same shape
// instead of dumping metadata mixed into a single raw-JSON blob.
export interface SplitAttributes {
  input: unknown;
  output: unknown;
  metadata: Record<string, string>;
  rest: Record<string, unknown>;
}

export function splitSpanAttributes(attributes: Record<string, unknown>): SplitAttributes {
  const { input, output, ...others } = attributes;
  const metadata: Record<string, string> = {};
  const rest: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(others)) {
    if (key.startsWith("metadata.")) {
      const shortKey = key.slice("metadata.".length);
      // Stringified by `update_current_span` — `None` (Python's `str(None)`)
      // means the field genuinely wasn't set; drop it rather than showing
      // the word "None".
      if (value !== "None") metadata[shortKey] = String(value);
    } else {
      rest[key] = value;
    }
  }
  return { input, output, metadata, rest };
}
