"""Query transformation for retrieval: one cheap LLM call that rewrites/
decomposes a search query into alternates and drafts a hypothetical answer
passage (HyDE). Widens dense-retrieval recall on under-specified or multi-part
questions — the caller (`tools.documents.search`) dense-searches each alternate
(and the HyDE passage) in addition to the original query and fuses the results.
Best-effort at the call site: a failure falls back to the original query.
Optionally takes recent conversation history alongside the query, so a
follow-up whose upstream rewrite is still ambiguous (e.g. references an
entity from two turns back) can be disambiguated here rather than silently
expanded/HyDE'd as-is."""

from pydantic import BaseModel, Field

from modules.base import BaseModule, ModuleConfig
from prompts.loader import load_prompt

DEFAULT_QUERY_EXPANSION_PROMPT = load_prompt("query_expansion").prompt


class QueryExpansionInput(BaseModel):
    query: str
    # Recent conversation turns, rendered as plain text, or "" when there is
    # none (or the caller chose not to supply it) — grounds the rewrite/HyDE
    # in what the query's own words don't carry, e.g. a referent named two
    # turns back ("the first one you mentioned"). The `query` string is
    # already expected to be self-contained (the calling tool's docstring
    # instructs the model to resolve pronouns before calling), but an
    # imperfect upstream rewrite otherwise leaves this module no way to
    # notice or correct the ambiguity — it would just expand/HyDE whatever
    # it's given.
    history: str = ""


class QueryExpansionOutput(BaseModel):
    # Alternate phrasings / sub-queries; may be empty for an already-specific
    # query. The caller caps how many it actually uses.
    queries: list[str] = Field(default_factory=list)
    # A HyDE passage — a plausible answer excerpt used only for similarity
    # search, never shown to the user; empty for non-informational queries.
    hypothetical_document: str = ""


class QueryExpansionModule(BaseModule[QueryExpansionInput, QueryExpansionOutput]):
    output_schema = QueryExpansionOutput

    def render_input(self, data: QueryExpansionInput) -> str:
        if data.history:
            return f"Recent conversation:\n{data.history}\n\nQuery: {data.query}"
        return f"Query: {data.query}"


def build_query_expansion_module(config: ModuleConfig, gateway=None) -> QueryExpansionModule:
    return QueryExpansionModule(config, gateway=gateway)
