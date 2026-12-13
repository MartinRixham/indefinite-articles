"""Chooses the LLM client for the configured provider."""

from collections.abc import Callable

from ..llm_config import LLMConfig
from .claude_code import ClaudeCode
from .llm import LLM


def create_llm(config: LLMConfig, deadline: Callable[[], float] | None = None) -> LLM:
    """The client for `config.provider`; `deadline` is as for `LLM`."""
    return LLM(config, deadline, ClaudeCode(config, deadline) if config.uses_claude_code else None)
