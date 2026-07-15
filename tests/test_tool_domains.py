"""Tests wiring the tool registry and the default (now-empty) task_tools
config — there is no per-task domain allowlist anymore, see
tools.router's module docstring."""

from settings import TutorSettings
from task_type import TaskType
from tools import DOMAIN_TOOLS, RAW_TOOLS_BY_DOMAIN, TOOL_REGISTRY, resolve_tools

_EXPECTED_TAXONOMY_NAMES = {
    "math_tools_agent",
    "text_tools_agent",
    "measurement_tools_agent",
    "quant_tools_agent",
    "datetime_tools_agent",
    "physics_tools_agent",
    "chemistry_tools_agent",
}


class TestDomainTools:
    def test_only_escalation_is_a_real_domain_tool(self):
        # Every other domain's "domain tool name" was a taxonomy label only,
        # and is gone entirely now (see tool_names.DomainToolName).
        assert {t.name for t in DOMAIN_TOOLS} == {"escalation_tools_agent"}

    def test_domain_tools_take_a_single_query_argument(self):
        for domain_tool in DOMAIN_TOOLS:
            assert set(domain_tool.args) == {"query"}

    def test_every_domain_tool_has_a_selection_docstring(self):
        for domain_tool in DOMAIN_TOOLS:
            assert domain_tool.description
            assert "Example:" in domain_tool.description


class TestRegistryContainsRawAndDomainTools:
    def test_escalation_domain_tool_registered(self):
        assert "escalation_tools_agent" in TOOL_REGISTRY

    def test_taxonomy_only_names_are_not_registered(self):
        # A former taxonomy label (e.g. "math_tools_agent") never resolves
        # to a bindable tool — only its domain's raw tools do.
        assert not (_EXPECTED_TAXONOMY_NAMES & set(TOOL_REGISTRY))

    def test_raw_tools_still_registered(self):
        assert {"calculate", "reverse_string", "convert_length", "descriptive_stats"} <= set(
            TOOL_REGISTRY
        )

    def test_no_name_collisions_between_raw_and_domain_tools(self):
        assert len(TOOL_REGISTRY) == len({t.name for t in TOOL_REGISTRY.values()})

    def test_resolve_ignores_unknown_names(self):
        tools = resolve_tools(["escalation_tools_agent", "not_a_tool"])
        assert [t.name for t in tools] == ["escalation_tools_agent"]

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
        settings = TutorSettings(_env_file=None)
        assert settings.tools_for(TaskType.CHAT) == []
        assert settings.tools_for(TaskType.HINT) == []
        assert settings.tools_for(TaskType.SOLUTION) == []
