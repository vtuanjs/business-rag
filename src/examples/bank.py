"""Aggregates the few-shot example bank from
`data/few_shot_examples/<domain>/<grade>/*.yaml` — the `examples` counterpart
of `prompts.loader.all_prompts`, grouped by `ToolDomain` the way `tools`
aggregates `RAW_TOOLS_BY_DOMAIN` from its domain packages. Each domain's
examples are authored as one YAML file per example
(`examples.loader.load_examples`), reviewed like any other data file — some
domains start with no files until curated.

`examples.catalog.sync_examples` (`just sync-examples`) embeds each
example's `question` and upserts it into `storages.postgres.FewShotExample`,
one row per `key` (globally unique across all domains, not just within one).
Growing the bank is adding a YAML file under the relevant domain/grade
directory and re-running the sync — no schema/code change needed elsewhere.
Add a new domain by mirroring an existing one: a
`data/few_shot_examples/<domain>/` directory (with at least an `any/`
grade subdirectory), then list it in `_EXAMPLE_DOMAINS` below.
"""

from examples.common import ExampleSpec
from examples.loader import load_examples
from tool_names import ToolDomain

# Mirrors tools._CATALOG_DOMAINS: the single place pairing a
# ToolDomain to the data/few_shot_examples/<domain>/ directory it scopes. Directory
# names match ToolDomain's string values.
_EXAMPLE_DOMAINS: list[ToolDomain] = [
    ToolDomain.MATH,
    ToolDomain.TEXT,
    ToolDomain.MEASUREMENT,
    ToolDomain.QUANT,
    ToolDomain.DATETIME,
    ToolDomain.PHYSICS,
    ToolDomain.CHEMISTRY,
]

EXAMPLES_BY_DOMAIN: dict[ToolDomain, list[ExampleSpec]] = {
    domain: load_examples(domain.value) for domain in _EXAMPLE_DOMAINS
}

# Flat list every domain's examples feed into — the shape
# examples.catalog.sync_examples/examples.retriever consume. Each
# ExampleSpec.domain (stamped by load_examples from its directory) rides
# along into the flat list, so ExampleRetriever can scope ranking by
# domain, not just ExampleOutputField.
EXAMPLES: list[ExampleSpec] = [
    example for examples in EXAMPLES_BY_DOMAIN.values() for example in examples
]

__all__ = ["EXAMPLES", "EXAMPLES_BY_DOMAIN", "ExampleSpec"]
