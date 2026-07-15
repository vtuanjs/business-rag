"""Unit tests for module `render_input` — pure content-shaping, no gateway
call needed — plus BaseModule's gateway-call wiring."""

from modules.base import ModuleConfig
from modules.hint import (
    DEFAULT_HINT_PROMPT,
    HintInput,
    HintModule,
    HintOutput,
    default_hint_config,
)
from modules.escalation import (
    EscalationInput,
    EscalationModule,
    EscalationOutput,
    default_escalation_config,
)
from modules.solution import SolutionInput, SolutionModule, default_solution_config


class RecordingGateway:
    """Records the kwargs BaseModule.run() calls chat() with."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    async def chat(self, messages, **kwargs):
        self.calls.append({"messages": list(messages), **kwargs})
        return self.reply


def test_hint_render_input_is_plain_text_without_an_image():
    module = HintModule(default_hint_config())
    content = module.render_input(HintInput(question="2+2", student_attempt="4"))
    assert isinstance(content, str)
    assert "2+2" in content
    assert "4" in content


def test_hint_render_input_is_multimodal_with_an_image():
    module = HintModule(default_hint_config())
    content = module.render_input(HintInput(question="2+2", image_url="data:image/png;base64,Zm9v"))
    assert content == [
        {"type": "text", "text": "Question:\n2+2"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,Zm9v"}},
    ]


def test_hint_render_input_includes_student_level_when_set():
    module = HintModule(default_hint_config())
    content = module.render_input(HintInput(question="2+2", student_level="Grade 8"))
    assert "Student level: Grade 8" in content


def test_hint_render_input_omits_student_level_when_unset():
    module = HintModule(default_hint_config())
    content = module.render_input(HintInput(question="2+2"))
    assert "Student level" not in content


def test_hint_output_unwraps_ollama_single_key_hint_objects():
    output = HintOutput.model_validate(
        {"hints": [{"hint": "Try factoring."}, "Plain string hint still works."]}
    )
    assert output.hints == ["Try factoring.", "Plain string hint still works."]


def test_hint_output_unwraps_ollama_multi_key_hint_objects():
    output = HintOutput.model_validate(
        {
            "hints": [
                {"display_math": True, "text": "What does $x^2-9$ resemble?"},
                "Plain string hint still works.",
            ]
        }
    )
    assert output.hints == [
        "What does $x^2-9$ resemble?",
        "Plain string hint still works.",
    ]


def test_solution_render_input_is_plain_text_without_an_image():
    module = SolutionModule(default_solution_config())
    content = module.render_input(SolutionInput(question="2+2"))
    assert content == "Question:\n2+2"


def test_solution_render_input_is_multimodal_with_an_image():
    module = SolutionModule(default_solution_config())
    content = module.render_input(
        SolutionInput(question="2+2", image_url="data:image/png;base64,Zm9v")
    )
    assert content == [
        {"type": "text", "text": "Question:\n2+2"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,Zm9v"}},
    ]


def test_solution_render_input_includes_student_level_when_set():
    module = SolutionModule(default_solution_config())
    content = module.render_input(
        SolutionInput(question="2+2", student_level="Grade 10 (High School)")
    )
    assert "Student level: Grade 10 (High School)" in content


def test_solution_render_input_omits_student_level_when_unset():
    module = SolutionModule(default_solution_config())
    content = module.render_input(SolutionInput(question="2+2"))
    assert "Student level" not in content


def test_escalation_render_input_is_plain_text():
    module = EscalationModule(default_escalation_config())
    content = module.render_input(EscalationInput(question="2+2"))
    assert content == "Question:\n2+2"


def test_default_escalation_config_enables_thinking():
    config = default_escalation_config()
    assert config.thinking is True


async def test_escalation_module_forwards_thinking_kwargs_to_gateway():
    gateway = RecordingGateway(reply=EscalationOutput(steps=["step 1"], final_answer="42"))
    module = EscalationModule(default_escalation_config(), gateway=gateway)
    await module.run(EscalationInput(question="hard question"))
    assert gateway.calls[0]["thinking"] is True
    assert gateway.calls[0]["schema"] is EscalationOutput


async def test_base_module_forwards_configured_max_tokens_to_gateway():
    from modules.hint import HintOutput

    gateway = RecordingGateway(reply=HintOutput(hints=["hint"]))
    config = ModuleConfig(system_prompt=DEFAULT_HINT_PROMPT, max_tokens=300)
    module = HintModule(config, gateway=gateway)
    await module.run(HintInput(question="2+2"))
    assert gateway.calls[0]["max_tokens"] == 300


async def test_base_module_defaults_max_tokens_to_none():
    from modules.hint import HintOutput

    gateway = RecordingGateway(reply=HintOutput(hints=["hint"]))
    module = HintModule(default_hint_config(), gateway=gateway)
    await module.run(HintInput(question="2+2"))
    assert gateway.calls[0]["max_tokens"] is None
