"""Chat requests answered by Claude through the Claude Code command line program.

Each request runs `claude -p` once, signed in with the user's Claude subscription, so it
counts towards that plan's usage limits rather than being billed per token. Claude has no
embedding models: embeddings still go to the local server, as in `LLM`.
"""

import json
import logging
import os
import subprocess
import time
from collections.abc import Callable

from ..config import LLMConfig
from .claude_code_program import ClaudeCodeProgram
from .llm import LLM, LLMError, LLMUnavailable

log = logging.getLogger(__name__)

# Claude Code prefers these to the subscription, which would bill every request to an API account.
_BILLED_CREDENTIALS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")

# HTTP statuses that are about this one request (malformed, too long), not the service.
_REQUEST_STATUSES = (400, 413)


class ClaudeCodeLLM(LLM):
    """An `LLM` whose chat requests go to Claude Code and whose embeddings stay local."""

    def __init__(self, config: LLMConfig, deadline: Callable[[], float] | None = None):
        super().__init__(config, deadline)
        self._program = ClaudeCodeProgram(config.claude_directory)

    def chat(self, system: str, user: str, json_mode: bool = False, purpose: str = "chat",
             thinking: bool = False) -> str:
        """Claude's answer. `thinking` requests (the rare profile rewrites) go to
        `claude_profile_model`. `json_mode` changes nothing: the prompts ask for JSON."""
        program = self._command()
        command = [
            program, "--print", "--output-format", "json",
            "--model", self.config.claude_profile_model if thinking else self.config.claude_model,
            "--effort", "medium" if thinking else "low",
            "--system-prompt", system,
            # Articles are untrusted text, so Claude gets no tools to be tricked into using.
            "--tools", "", "--strict-mcp-config",
            # Nothing from the user's own Claude Code set-up, and no transcripts on disk.
            "--setting-sources", "", "--no-session-persistence",
        ]
        kind = f"claude {purpose}"
        limit = self._limit(kind)
        started = time.monotonic()
        try:
            # The prompt goes to stdin: it can be too long for an argument, and
            # arguments are visible to other users.
            finished = subprocess.run(command, input=user, capture_output=True, encoding="utf-8", errors="replace",
                                      env=self._environment(), cwd="/", timeout=limit.seconds)
        except subprocess.TimeoutExpired:
            raise self._stalled(kind, limit) from None
        except OSError as error:
            raise LLMUnavailable(f"cannot run Claude Code ({program}): {error}") from None
        text = _answer(finished)
        self._observe(kind, time.monotonic() - started)
        return text

    def _command(self) -> str:
        """The program to run: the configured one, or our own copy (downloaded if need be)."""
        if self.config.claude_command:
            return self.config.claude_command
        return str(self._program.ensure() if self.config.pull_models else self._program.path)

    def pull_missing_models(self) -> None:
        """Also fetches or updates our own copy of Claude Code."""
        if not self.config.claude_command:
            self._program.update()
        super().pull_missing_models()

    def _environment(self) -> dict[str, str]:
        environment = {name: value for name, value in os.environ.items() if name not in _BILLED_CREDENTIALS}
        environment["DISABLE_AUTOUPDATER"] = "1"
        if self.config.claude_token:
            environment["CLAUDE_CODE_OAUTH_TOKEN"] = self.config.claude_token
        return environment

    def local_models(self) -> list[str]:
        return [self.config.embedding_model] if self.config.embedding_model else []

    def on_cpu_only(self) -> bool:
        return False  # the chat model doesn't run here


def _answer(finished: subprocess.CompletedProcess[str]) -> str:
    """The answer in Claude Code's JSON result.

    Raises LLMError if this request was the problem, and LLMUnavailable for anything that
    would fail the next request too: a usage limit, an expired sign-in, an overloaded server."""
    try:
        result = json.loads(finished.stdout)
    except ValueError:
        result = None
    if not isinstance(result, dict):
        detail = (finished.stderr.strip() or finished.stdout.strip())[-300:]
        raise LLMUnavailable(f"Claude Code failed (exit status {finished.returncode}): {detail}")
    text = result.get("result")
    if result.get("stop_reason") == "refusal":
        raise LLMError(f"Claude declined to answer: {str(text)[:300]}")
    if result.get("is_error") or finished.returncode != 0:
        status = result.get("api_error_status")
        error_class = LLMError if status in _REQUEST_STATUSES else LLMUnavailable
        raise error_class(f"Claude Code: {str(text or result.get('subtype'))[:300]}")
    if not isinstance(text, str):
        raise LLMError(f"unexpected Claude Code result: {str(result)[:300]}")
    log.debug("Claude Code usage: %s", result.get("usage"))
    return text
