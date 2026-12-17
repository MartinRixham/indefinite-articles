"""The providers that can answer chat requests, and `create_llm`, which picks one.

A provider is chosen with `provider` in the config's [llm] section. To add one: write a
`ChatClient` for it (`openai_chat.OpenAIChat` already covers OpenAI-compatible APIs),
a `Provider` here that makes it, list that in `PROVIDERS`, add its name to
`llm_config.PROVIDER_NAMES` and its settings to `LLMConfig` and the `dist/` files.
Embeddings always go to the local server at `base_url`.
"""

from collections.abc import Callable
from typing import Protocol

from ..llm_config import LLMConfig
from .chat_client import ChatClient
from .claude_code import ClaudeCode
from .endpoint import Endpoint
from .llm import LLM
from .openai_chat import OpenAIChat
from .wait_limits import WaitLimits


class Provider(Protocol):
    def label(self, config: LLMConfig) -> str:
        """Which model answers chat requests, and where, for logs and reports."""
        ...

    def chat_client(self, config: LLMConfig, waits: WaitLimits) -> ChatClient:
        """The client for chat requests; it times them with `waits`, which the `LLM` shares."""
        ...


class LocalProvider:
    """The OpenAI-compatible server at `base_url` (Ollama or llama.cpp)."""

    def label(self, config: LLMConfig) -> str:
        return f"{config.model} at {config.base_url}"

    def chat_client(self, config: LLMConfig, waits: WaitLimits) -> ChatClient:
        return OpenAIChat(Endpoint(config.base_url, config.api_key, waits), config.model, config.temperature,
                          local=True)


class ClaudeCodeProvider:
    """Claude, through the Claude Code program and the user's subscription."""

    def label(self, config: LLMConfig) -> str:
        return f"{config.claude_model} through Claude Code"

    def chat_client(self, config: LLMConfig, waits: WaitLimits) -> ChatClient:
        return ClaudeCode(config, waits)


PROVIDERS: dict[str, Provider] = {"local": LocalProvider(), "claude-code": ClaudeCodeProvider()}


def chat_label(config: LLMConfig) -> str:
    """Which model answers chat requests, and where, for logs and reports."""
    return PROVIDERS[config.provider].label(config)


def create_llm(config: LLMConfig, deadline: Callable[[], float] | None = None) -> LLM:
    """The client for `config.provider`. `deadline`, if given, returns the epoch time by
    which every request must finish (the service passes the next digest time)."""
    waits = WaitLimits(deadline)
    return LLM(config, waits, PROVIDERS[config.provider].chat_client(config, waits))
