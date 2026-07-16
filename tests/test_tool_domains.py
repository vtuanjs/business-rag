"""Tests wiring the tool registry and the default (now-empty) task_tools
config — there is no per-task domain allowlist anymore, see
tools.router's module docstring."""

from settings import RagSettings
from task_type import TaskType
from tools import DOMAIN_TOOLS, RAW_TOOLS_BY_DOMAIN, TOOL_REGISTRY, resolve_tools

_EXPECTED_TAXONOMY_NAMES = {
    "business_data_agent",
}


class TestDomainTools:
    def test_only_search_documents_is_a_real_domain_tool(self):
        # search_documents is bound unconditionally by ToolRouter, the
        # same shape the old escalation_tools_agent used — see
        # tool_names.DomainToolName.
        assert {t.name for t in DOMAIN_TOOLS} == {"search_documents"}

    def test_domain_tools_take_a_single_query_argument(self):
        for domain_tool in DOMAIN_TOOLS:
            assert set(domain_tool.args) == {"query"}


class TestRegistryContainsRawAndDomainTools:
    def test_search_documents_registered(self):
        assert "search_documents" in TOOL_REGISTRY

    def test_taxonomy_only_names_are_not_registered(self):
        # A former taxonomy label never resolves to a bindable tool — only
        # its domain's raw tools do.
        assert not (_EXPECTED_TAXONOMY_NAMES & set(TOOL_REGISTRY))

    def test_no_name_collisions_between_raw_and_domain_tools(self):
        assert len(TOOL_REGISTRY) == len({t.name for t in TOOL_REGISTRY.values()})

    def test_resolve_ignores_unknown_names(self):
        tools = resolve_tools(["search_documents", "not_a_tool"])
        assert [t.name for t in tools] == ["search_documents"]

    def test_resolve_empty(self):
        assert resolve_tools(None) == []
        assert resolve_tools([]) == []


class TestDomainCoverage:
    def test_raw_tool_names_do_not_overlap_across_domains(self):
        seen: set[str] = set()
        for domain, tools in RAW_TOOLS_BY_DOMAIN.items():
            names = {tool.name for tool in tools}
            assert not (names & seen), f"{domain} overlaps with another domain"
            seen |= names

    def test_every_raw_tool_is_in_the_registry(self):
        for tools in RAW_TOOLS_BY_DOMAIN.values():
            assert {tool.name for tool in tools} <= set(TOOL_REGISTRY)


class TestTaskToolsDefaultsToEmpty:
    def test_chat_has_no_raw_tool_name_override_by_default(self):
        # No per-task domain allowlist anymore: task_tools defaults to
        # empty, meaning "always full-catalog 2-layer routing" — see
        # tools.router's module docstring.
        settings = RagSettings(_env_file=None)
        assert settings.tools_for(TaskType.CHAT) == []
