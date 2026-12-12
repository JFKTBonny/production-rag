"""The LLM call, isolated behind a tiny interface.

Keeping generation behind ``Generator`` means tests can use a fake that returns
canned text, and you can switch providers without touching the pipeline.

Production concerns handled here
--------------------------------
* **Retries and timeouts**: the Anthropic SDK retries 429/5xx/connection errors
  with exponential back-off (``max_retries``); ``timeout`` bounds the worst case.
* **Usage accounting**: token counts are returned with every generation so the
  pipeline can log cost per request.
* **No silent truncation**: if the model stops because it hit ``max_tokens``,
  we log a warning - a truncated answer may have lost its citations.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from rag.config import Settings
from rag.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from rag.models import RetrievedChunk

log = logging.getLogger(__name__)


@dataclass(slots=True)
class Generation:
    text: str
    usage: dict[str, int] = field(default_factory=dict)
    stop_reason: str | None = None


class Generator(Protocol):
    def generate(self, question: str, chunks: Sequence[RetrievedChunk]) -> Generation: ...


class AnthropicGenerator:
    def __init__(
        self,
        model: str,
        max_tokens: int = 1024,
        temperature: float | None = None,
        api_key: str | None = None,
        timeout_s: float = 60.0,
    ):
        import anthropic

        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        # api_key=None lets the SDK read ANTHROPIC_API_KEY itself.
        self._client = anthropic.Anthropic(api_key=api_key, max_retries=3, timeout=timeout_s)

    def generate(self, question: str, chunks: Sequence[RetrievedChunk]) -> Generation:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": build_user_prompt(question, chunks)}],
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature

        response = self._client.messages.create(**kwargs)
        text = "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        ).strip()
        if response.stop_reason == "max_tokens":
            log.warning("answer truncated at max_tokens", extra={"model": self.model})
        return Generation(
            text=text,
            usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
            stop_reason=response.stop_reason,
        )


def build_generator(settings: Settings) -> Generator:
    key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
    return AnthropicGenerator(
        model=settings.llm_model,
        max_tokens=settings.llm_max_tokens,
        temperature=settings.llm_temperature,
        api_key=key,
        timeout_s=settings.llm_timeout_s,
    )
