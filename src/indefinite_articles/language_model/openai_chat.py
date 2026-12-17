"""Chat requests to an OpenAI-compatible chat completions API."""

import re
from typing import Any

from .endpoint import Endpoint

# A reasoning model's thoughts, when the server leaves them in the answer text.
_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class OpenAIChat:
    """A `ChatClient` that sends chat requests to `endpoint`'s /chat/completions."""

    def __init__(self, endpoint: Endpoint, model: str, temperature: float, local: bool):
        """`local`: the endpoint is the local server, which `LLM` manages (see `local_model`)."""
        self.endpoint = endpoint
        self.model = model
        self.temperature = temperature
        self.local = local

    @property
    def local_model(self) -> str:
        return self.model if self.local else ""

    def chat(self, system: str, user: str, json_mode: bool, purpose: str, thinking: bool) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
        }
        if thinking:
            # Ollama: no reasoning_effort leaves thinking at the model's default, which is
            # on for reasoning models, and asking for it outright fails on models without
            # it. llama.cpp: enable_thinking. The thoughts stream separately from the
            # answer and still count as progress for the stall timeout.
            body["chat_template_kwargs"] = {"enable_thinking": True}
        else:
            # No thinking: it makes every request many times slower and uses up context,
            # for little gain at rating articles. The first field is for Ollama, the
            # second for llama.cpp; other models ignore both.
            body["reasoning_effort"] = "none"
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        text = self.endpoint.stream("/chat/completions", body, purpose)
        if thinking:
            # A server that doesn't separate the thoughts leaves them in the answer.
            text = _THINK_BLOCK.sub("", text)
        return text

    def update(self) -> None:
        pass  # a local model is downloaded by `LLM.pull_missing_models`
