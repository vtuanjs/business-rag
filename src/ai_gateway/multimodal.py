"""Multimodal message-content helpers — pure, no provider SDK imports. The
gateway owns provider wire-format knowledge generically (it already knows
about `tools`/`schema`/`thinking`), even though it never builds `BaseMessage`
objects itself; callers (API routes, flows) use this to shape a message's
`content` list before handing it to `AIGateway.chat`.
"""

import base64


def image_content_block(data: bytes, content_type: str) -> dict:
    """A LangChain-standard image content block, encoded as a base64 data
    URI — the cross-provider shape accepted by OpenAI/Anthropic/Gemini
    integrations via LangChain."""
    encoded = base64.b64encode(data).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{content_type};base64,{encoded}"}}
