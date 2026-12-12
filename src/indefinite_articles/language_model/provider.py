"""Chooses the LLM client for the configured provider."""

from collections.abc import Callable

from ..config import LLMConfig
from .claude_code import ClaudeCodeLLM
from .llm import LLM


def create_llm(config: LLMConfig, deadline: Callable[[], float] | None = None) -> LLM:
    """The client for `config.provider`; `deadline` is as for `LLM`."""
    return (ClaudeCodeLLM if config.uses_claude_code else LLM)(config, deadline)
