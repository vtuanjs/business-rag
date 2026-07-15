"""Escalation domain: the catch-all tool domain for a computational question
none of the other domains cover (see `agent.py`). Deliberately has no
`tools.py` and an empty `RAW_TOOLS` — unlike every other domain under
`tools/`, this one wraps no raw domain tools, only a
stronger-model escalation call."""

from tools.escalation.agent import escalation_tools_agent as DOMAIN_TOOL

RAW_TOOLS: list = []

__all__ = ["DOMAIN_TOOL", "RAW_TOOLS"]
