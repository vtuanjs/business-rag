"""Ad hoc tool-selection stress check for one domain's raw tools, run
directly against the live model chain (`just check-tool-domain`) — separate
from the golden-set runner (`evals.__main__`), which asserts a
fixed set of curated cases.

Why this exists: the mocked test suite scripts the gateway's replies, so it
can only prove control flow (retries, error handling) — it can't catch a
live model actually picking the wrong tool. That failure mode is invisible
until a real model call is made, and it gets more likely as a domain's
tools grow more numerous or their descriptions/parameters start to overlap
(e.g. two tools that both mention "concentration"). Run this against any
new tool that could plausibly be confused with an existing one in its
domain, repeating the call several times since model behavior is not
perfectly deterministic even at temperature 0.

Binds the domain's `RAW_TOOLS` directly to one bounded Reason->Act->Observe
loop (mirroring how the 2-layer router binds them in production, minus the
routing step itself — this always exercises the full domain's tool set) and
reports the final text answer, same shape as before the per-domain sub-agent
(`tools.domain_agent.ToolDomainAgent`, removed once the router started
binding raw tools directly in every case) was removed.
"""

import argparse
import asyncio
import importlib

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from ai_gateway import AIGateway, GatewayError, get_gateway

_SYSTEM_PROMPT = (
    "You are a tool-selection stress test. Never compute results yourself — "
    "always call your tools. Answer with just the result(s), concisely."
)


def _load_raw_tools(domain: str) -> list[BaseTool]:
    module = importlib.import_module(f"tools.{domain}")
    return list(module.RAW_TOOLS)


async def _run_once(tools: list[BaseTool], question: str, max_rounds: int = 3) -> str:
    gateway: AIGateway = get_gateway()
    by_name = {tool.name: tool for tool in tools}
    messages: list = [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=question)]

    for _ in range(max_rounds):
        try:
            reply = await gateway.chat(messages, temperature=0.0, tools=tools)
        except GatewayError as exc:
            return f"Error: no tool-capable model available: {exc}"

        calls = getattr(reply, "tool_calls", None)
        if not calls:
            return str(reply.content)

        messages.append(reply)
        for call in calls:
            tool = by_name.get(call["name"])
            if tool is None:
                content = f"Error: unknown tool {call['name']!r}."
            else:
                try:
                    content = str(await tool.ainvoke(call["args"]))
                except Exception as exc:  # noqa: BLE001 — surfaced to the model
                    content = f"Error: tool {call['name']!r} failed: {exc}"
            messages.append(
                ToolMessage(content=content, tool_call_id=call["id"], name=call["name"])
            )

    try:
        reply: AIMessage = await gateway.chat(messages, temperature=0.0)
    except GatewayError as exc:
        return f"Error: round budget exhausted, could not summarize: {exc}"
    return str(reply.content)


async def _run_many(tools: list[BaseTool], question: str, tries: int) -> list[str]:
    return [await _run_once(tools, question) for _ in range(tries)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", help="Tool domain package name, e.g. chemistry, physics")
    parser.add_argument("question", help="Natural-language question to run against the domain")
    parser.add_argument("--expect", default=None, help="Substring the answer must contain to pass")
    parser.add_argument("--tries", type=int, default=5, help="Number of repeated runs (default 5)")
    args = parser.parse_args()

    tools = _load_raw_tools(args.domain)
    results = asyncio.run(_run_many(tools, args.question, args.tries))

    passed = 0
    for i, result in enumerate(results):
        ok = args.expect is None or args.expect in result
        passed += ok
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] run {i}: {result[:200]}")

    print(f"\n{passed}/{len(results)} passed")
    if args.expect is not None and passed < len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
