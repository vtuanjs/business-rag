"""Module: the smallest reusable LLM-call unit.

Every discrete LLM capability (hint generation, solution generation,
question classification, ...) is a Module subclass with a typed Pydantic
input/output and a ModuleConfig. This forces every call site to be
configurable (model chain, temperature, prompt) and typed, instead of ad hoc
`llm.invoke(...)` calls scattered around the codebase.

Flows compose modules; graph nodes call flows. Modules never talk to a
provider SDK directly — always through the AIGateway, so every call gets
fallback + circuit breaking for free.
"""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from ai_gateway import AIGateway, get_gateway
from ai_gateway.thinking import DEFAULT_THINKING_BUDGET_TOKENS

InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel)


class ModuleConfig(BaseModel):
    """Per-module runtime configuration. Prompts are config, not code."""

    model_chain: list[str] | None = None  # None -> gateway default chain
    temperature: float = 0.0
    system_prompt: str
    max_tokens: int | None = None  # None -> provider default output cap
    # Extended/deliberate reasoning (see ai_gateway.thinking) — a no-op on
    # models with no known thinking mode, so this is safe to enable broadly.
    thinking: bool = False
    thinking_budget_tokens: int = DEFAULT_THINKING_BUDGET_TOKENS


class BaseModule(ABC, Generic[InputT, OutputT]):
    output_schema: type[BaseModel]

    def __init__(self, config: ModuleConfig, gateway: AIGateway | None = None):
        self.config = config
        self.gateway = gateway or get_gateway()

    @abstractmethod
    def render_input(self, data: InputT) -> str | list[dict]:
        """Render the typed input into the human-turn prompt content: plain
        text, or a multimodal content-block list (see
        `ai_gateway.multimodal.image_content_block`) when the input carries
        an image."""

    async def run(self, data: InputT, *, config: dict | None = None) -> OutputT:
        result = await self.gateway.chat(
            [
                SystemMessage(content=self.config.system_prompt),
                HumanMessage(content=self.render_input(data)),
            ],
            model_chain=self.config.model_chain,
            temperature=self.config.temperature,
            schema=self.output_schema,
            max_tokens=self.config.max_tokens,
            thinking=self.config.thinking,
            thinking_budget_tokens=self.config.thinking_budget_tokens,
            config=config,
        )
        return result  # type: ignore[return-value] — gateway parsed into output_schema
