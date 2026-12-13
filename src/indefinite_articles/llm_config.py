"""The `[llm]` section of the config file."""

from dataclasses import dataclass
from pathlib import Path

from .config_section import ConfigError, copy_settings, secret


@dataclass
class LLMConfig:
    provider: str = "local"  # what answers chat requests: local (base_url) | claude-code
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "qwen3:14b"
    api_key: str = ""
    embedding_model: str = "qwen3-embedding:0.6b"
    embedding_prefix: str = "Instruct: Identify the topic of the given news article\nQuery: "
    embedding_batch: int = 64
    max_prompt_chars: int = 24000
    temperature: float = 0.2
    require_gpu: bool = True  # refuse to run if Ollama loads the model on CPU only
    pull_models: bool = True  # have Ollama download missing models when the service starts
    claude_model: str = "claude-haiku-5-5"
    claude_profile_model: str = "claude-opus-5-5"  # rewrites the reader profile
    claude_command: str = ""  # empty: a copy the service downloads to claude_directory
    claude_directory: str = "claude-code"  # set by load(): next to the database
    claude_token: str = ""  # from `claude setup-token`; empty: Claude Code's own sign-in

    @property
    def uses_claude_code(self) -> bool:
        return self.provider == "claude-code"

    @property
    def chat_label(self) -> str:
        """Which model answers chat requests, and where, for logs and reports."""
        if self.uses_claude_code:
            return f"{self.claude_model} through Claude Code"
        return f"{self.model} at {self.base_url}"

    @classmethod
    def from_section(cls, section: dict, base: Path) -> "LLMConfig":
        llm = cls()
        copy_settings(llm, section, ("base_url", "model", "api_key", "max_prompt_chars", "temperature",
                                      "embedding_model", "embedding_prefix", "embedding_batch", "require_gpu",
                                      "pull_models", "provider", "claude_model", "claude_profile_model",
                                      "claude_command"))
        if llm.provider not in ("local", "claude-code"):
            raise ConfigError(f"llm.provider must be local or claude-code, got {llm.provider!r}")
        llm.claude_token = secret(section, "claude_token", base)
        if section.get("api_key_file"):
            llm.api_key = secret(section, "api_key", base)
        llm.base_url = llm.base_url.rstrip("/")
        return llm
