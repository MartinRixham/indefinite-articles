"""Chat requests answered by Claude through the Claude Code command line program.

Each request runs `claude -p` once, signed in with the user's Claude subscription, so it
counts towards that plan's usage limits rather than being billed per token. Claude has no
embedding models: `LLM` still sends embeddings to the local server.
"""

import json
import logging
import os
import subprocess
import tempfile
import time

from ..llm_config import LLMConfig
from .claude_code_program import ClaudeCodeProgram
from .errors import LLMError, LLMUnavailable
from .wait_limits import WaitLimits

log = logging.getLogger(__name__)

# Claude Code prefers these to the subscription, which would bill every request to an API account.
_BILLED_CREDENTIALS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")

# Merged into Claude Code's API requests through CLAUDE_CODE_EXTRA_BODY. Its own switches
# (MAX_THINKING_TOKENS=0, --thinking disabled and others) don't stop Haiku 5.5 from thinking.
_NO_THINKING = {"thinking": {"type": "disabled"}}

# HTTP statuses that are about this one request (malformed, too long), not the service.
_REQUEST_STATUSES = (400, 413)


class ClaudeCode:
    """A `ChatClient` that has Claude Code answer the chat requests of an `LLM`."""

    def __init__(self, config: LLMConfig, waits: WaitLimits):
        """`waits` times the requests (as "claude <purpose>")."""
        self.config = config
        self.waits = waits
        self._program = ClaudeCodeProgram(config.claude_directory)

    @property
    def local_model(self) -> str:
        return ""

    def chat(self, system: str, user: str, json_mode: bool, purpose: str, thinking: bool) -> str:
        """Claude's answer. `thinking` requests (the rare profile rewrites) go to
        `claude_profile_model`. `json_mode` is left to the prompt, which asks for JSON."""
        program = self._command()
        model = self.config.claude_profile_model if thinking else self.config.claude_model
        # Other current models, such as Opus 5.5 and Sonnet 5.5, reject a request that turns thinking off.
        thinking_off = not thinking and "haiku" in model
        command = [
            program, "--print", "--output-format", "json",
            "--model", model,
            "--effort", "medium" if thinking else "low",
            # Articles are untrusted text, so Claude gets no tools to be tricked into using.
            "--tools", "", "--strict-mcp-config",
            # Nothing from the user's own Claude Code set-up, and no transcripts on disk.
            "--setting-sources", "", "--no-session-persistence",
        ]
        kind = f"claude {purpose}"
        limit = self.waits.limit(kind)
        started = time.monotonic()
        try:
            # The prompts go to a private file and stdin: they can be too long for an
            # argument, and arguments are visible to other users.
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", errors="replace",
                                             prefix="indefinite-articles-") as system_file:
                system_file.write(system)
                system_file.flush()
                finished = subprocess.run([*command, "--system-prompt-file", system_file.name], input=user,
                                          capture_output=True, encoding="utf-8", errors="replace",
                                          env=self._environment(thinking_off), cwd="/", timeout=limit.seconds)
        except subprocess.TimeoutExpired:
            raise self.waits.stalled(kind, limit) from None
        except OSError as error:
            raise LLMUnavailable(f"cannot run Claude Code ({program}): {error}") from None
        text = _answer(finished, thinking_off)
        self.waits.observe(kind, time.monotonic() - started)
        return text

    def _command(self) -> str:
        """The program to run: the configured one, or our own copy (downloaded if need be)."""
        if self.config.claude_command:
            return self.config.claude_command
        return str(self._program.ensure() if self.config.pull_models else self._program.path)

    def update(self) -> None:
        """Fetch or update our own copy of Claude Code, if that is the one in use."""
        if not self.config.claude_command:
            self._program.update()

    def _environment(self, thinking_off: bool) -> dict[str, str]:
        environment = {name: value for name, value in os.environ.items() if name not in _BILLED_CREDENTIALS}
        environment["DISABLE_AUTOUPDATER"] = "1"
        if thinking_off:
            environment["CLAUDE_CODE_EXTRA_BODY"] = json.dumps(_NO_THINKING)
        if self.config.claude_token:
            environment["CLAUDE_CODE_OAUTH_TOKEN"] = self.config.claude_token
        return environment


def _answer(finished: subprocess.CompletedProcess[str], thinking_off: bool) -> str:
    """The answer in Claude Code's JSON result. Warns if Claude thought despite `thinking_off`.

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
    usage = result.get("usage") or {}
    log.debug("Claude Code usage: %s", usage)
    thinking_tokens = (usage.get("output_tokens_details") or {}).get("thinking_tokens")
    if thinking_off and thinking_tokens:
        log.warning("Claude used %d thinking tokens although thinking is turned off", thinking_tokens)
    return text
