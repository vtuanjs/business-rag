"""Build a provider-shaped fine-tuning training file from the curated corpus.

The output is JSONL in the chat-completions format every major fine-tune API
(OpenAI, Together, Fireworks, …) accepts — one JSON object per line with a
`messages` array. This is the real, portable artefact of the whole pipeline:
even though this repo *simulates* the training run itself, the file it feeds
in is genuine and could be handed to a real provider unchanged.

Only *positive* examples are exported: a 👎 (`FEEDBACK_DOWN`) example is
valuable for error analysis but must never become a target the model is
trained to imitate. Filtering that out here (not relying on the reviewer) is a
safety property, so keep it in code.
"""

import json
from collections.abc import Sequence

from storages import TrainingExample, TrainingExampleSource

# Object-store key prefix for uploaded training files, one per fine-tune job.
TRAINING_FILE_PREFIX = "finetune/"

_NEGATIVE_SOURCES = frozenset({TrainingExampleSource.FEEDBACK_DOWN})


def is_positive(example: TrainingExample) -> bool:
    """A example safe to train the model to imitate: not a thumbs-down, and
    with real content on both sides."""
    if example.source in _NEGATIVE_SOURCES:
        return False
    return bool(example.prompt.strip()) and bool(example.completion.strip())


def build_training_file(
    examples: Sequence[TrainingExample], *, system_prompt: str | None = None
) -> tuple[bytes, list[str]]:
    """Serialize the positive examples into JSONL bytes and return them
    alongside the ids actually included (so the caller can flip those to
    `EXPORTED`). Non-positive examples are silently dropped — see module
    docstring."""
    lines: list[str] = []
    included: list[str] = []
    for example in examples:
        if not is_positive(example):
            continue
        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": example.prompt})
        messages.append({"role": "assistant", "content": example.completion})
        lines.append(json.dumps({"messages": messages}, ensure_ascii=False))
        included.append(example.id)
    payload = ("\n".join(lines) + "\n").encode("utf-8") if lines else b""
    return payload, included
