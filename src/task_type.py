"""Task identifiers for per-task model routing.

Each capability the RAG backend serves (chat, chunk enrichment, figure
captioning, ...) can be pinned to its own model chain via
settings.RagSettings. New capabilities register here instead of introducing
another ad hoc string scattered across the codebase.
"""

from enum import Enum


class TaskType(str, Enum):
    CHAT = "chat"
    # Not a user-facing capability: the LLM-as-judge scoring eval criteria
    # (modules.judge). Registered here so its model chain routes
    # through the same config as everything else.
    JUDGE = "judge"
    # Not a user-facing capability: rolling chat-history summarization
    # (modules.summary), called from agents.flows.rag_flow.RagFlow.chat_reply.
    MEMORY = "memory"
    # Not a user-facing capability of its own: the Layer-1 intent classifier
    # of the 2-layer tool router (modules.router / tools.
    # router) that picks which tool domain a request belongs to. A fast, cheap
    # classification task — routed through the LIGHT tier by default.
    ROUTER = "router"
    # Ingestion-time: one cheap LLM call per chunk that produces a short
    # situating header (doc title + section) prepended to the embed text
    # (ingestion.enrich). Routed through the LIGHT tier by default.
    CONTEXTUALIZE = "contextualize"
    # Ingestion-time: captions a figure cropped out of a source document
    # (ingestion.figures) via a vision-capable model.
    CAPTION = "caption"
    # Ingestion-time: one LLM call per chunk that extracts named entities and
    # relations between them (ingestion.entities), building a lightweight
    # per-document knowledge graph. Routed through the STANDARD tier —
    # structured multi-entity/relation extraction needs more than LIGHT.
    ENTITY_EXTRACTION = "entity_extraction"
    # Retrieval-time: one cheap LLM call that rewrites/decomposes the search
    # query into alternates and drafts a hypothetical answer passage (HyDE),
    # widening dense-retrieval recall (retrieval, modules.query_expansion).
    # A short, structured call — LIGHT tier by default.
    QUERY_EXPANSION = "query_expansion"
    # Ingestion-time: one cheap LLM call per chunk that generates the questions
    # a user might ask that the chunk answers, plus synonyms/abbreviations
    # (Doc2Query / document expansion, ingestion.expand). The generated text is
    # concatenated into the chunk's *embedded* text and full-text index (never
    # shown to the user or fed to the reranker), widening recall for colloquial
    # or keyword queries against academic/terse source text. LIGHT tier.
    DOC_EXPANSION = "doc_expansion"
    # Not a user-facing capability of its own: the tool loop's verify-before-
    # final-answer gate (modules.verify / agents.flows.rag_flow.RagFlow.
    # chat_reply) — judges whether a round's tool-call-free reply actually
    # satisfies the request, or whether the loop stopped one round early
    # (e.g. a query needing two domains' tools where only the first ran). A
    # short yes/no-with-reasoning judgment — LIGHT tier by default.
    VERIFY_ANSWER = "verify_answer"
