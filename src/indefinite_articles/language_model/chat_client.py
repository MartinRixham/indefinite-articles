"""What a provider's chat client must do; see `provider.py`."""

from typing import Protocol


class ChatClient(Protocol):
    """Answers the chat requests of an `LLM`. Each `provider.Provider` makes one."""

    @property
    def local_model(self) -> str:
        """The chat model if the local server (`base_url`) runs it, otherwise ''. `LLM` has
        Ollama download it and checks that it runs on the GPU."""
        ...

    def chat(self, system: str, user: str, json_mode: bool, purpose: str, thinking: bool) -> str:
        """The model's answer; the arguments are as for `LLM.chat`. Raises `LLMUnavailable`
        for failures that would also hit the next request, `LLMError` for the others."""
        ...

    def update(self) -> None:
        """Fetch or update whatever the client needs to run. Called at start-up."""
        ...
