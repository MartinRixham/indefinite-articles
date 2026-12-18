import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from indefinite_articles.config_section import ConfigError
from indefinite_articles.llm_config import LLMConfig
from indefinite_articles.language_model.claude_code import ClaudeCode
from indefinite_articles.language_model.claude_code_program import ClaudeCodeProgram
from indefinite_articles.language_model.errors import LLMError, LLMUnavailable
from indefinite_articles.language_model.llm import LLM
from indefinite_articles.language_model.openai_chat import OpenAIChat
from indefinite_articles.language_model.provider import PROVIDERS, chat_label, create_llm
from indefinite_articles.llm_config import PROVIDER_NAMES

# Stands in for `claude`: records how it was called, then prints the prepared output.
STAND_IN = """#!{python}
import json, os, pathlib, sys, time
directory = pathlib.Path({directory!r})
system_file = pathlib.Path(sys.argv[sys.argv.index("--system-prompt-file") + 1])
(directory / "call.json").write_text(json.dumps({{
    "arguments": sys.argv[1:], "prompt": sys.stdin.read(), "environment": dict(os.environ),
    "system": system_file.read_text(encoding="utf-8"), "system_mode": system_file.stat().st_mode & 0o777}}))
reply = json.loads((directory / "reply.json").read_text())
time.sleep(reply["delay"])
print(reply["output"])
print(reply["errors"], file=sys.stderr)
sys.exit(reply["status"])
"""


class ClaudeCodeTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        command = self.directory / "claude"
        command.write_text(STAND_IN.format(python=sys.executable, directory=str(self.directory)))
        command.chmod(0o755)
        self.config = LLMConfig(provider="claude-code", claude_command=str(command), claude_token="token")
        self.llm = create_llm(self.config)

    def _reply(self, output: object, status: int = 0, errors: str = "", delay: float = 0) -> None:
        text = output if isinstance(output, str) else json.dumps(output)
        (self.directory / "reply.json").write_text(
            json.dumps({"output": text, "status": status, "errors": errors, "delay": delay}))

    def _call(self) -> dict:
        return json.loads((self.directory / "call.json").read_text())

    def _option(self, name: str) -> str:
        arguments = self._call()["arguments"]
        return arguments[arguments.index(name) + 1]

    def test_provider_selects_the_client(self) -> None:
        self.assertIsInstance(self.llm.chat_client, ClaudeCode)
        self.assertIsInstance(create_llm(LLMConfig()).chat_client, OpenAIChat)

    def test_every_provider_name_is_implemented(self) -> None:
        self.assertEqual(set(PROVIDERS), set(PROVIDER_NAMES))

    def test_chat(self) -> None:
        self._reply({"is_error": False, "stop_reason": "end_turn", "result": '```json\n{"score": 7}\n```'})
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "billed", "ANTHROPIC_AUTH_TOKEN": "billed"}):
            self.assertEqual(self.llm.chat_json("Rate it — é.", "Article — é", purpose="score"), {"score": 7})
        call = self._call()
        self.assertEqual(call["prompt"], "Article — é")
        self.assertEqual(call["system"], "Rate it — é.")
        self.assertEqual(call["system_mode"], 0o600)  # it holds the reader's profile
        self.assertFalse(Path(self._option("--system-prompt-file")).exists())
        self.assertEqual(self._option("--model"), "claude-haiku-5-5")
        self.assertEqual(self._option("--tools"), "")  # article text must not be able to run anything
        self.assertEqual(call["environment"]["CLAUDE_CODE_OAUTH_TOKEN"], "token")
        self.assertNotIn("token", call["arguments"])
        self.assertNotIn("ANTHROPIC_API_KEY", call["environment"])
        self.assertNotIn("ANTHROPIC_AUTH_TOKEN", call["environment"])
        self.assertIn("claude score", self.llm.slowest_waits())

    def test_thinking_uses_the_profile_model(self) -> None:
        self._reply({"is_error": False, "result": "- Likes Rust"})
        self.assertEqual(self.llm.chat("system", "user", thinking=True), "- Likes Rust")
        self.assertEqual(self._option("--model"), "claude-opus-5-5")
        self.assertNotIn("CLAUDE_CODE_EXTRA_BODY", self._call()["environment"])

    def test_thinking_is_turned_off_for_haiku_only(self) -> None:
        self._reply({"is_error": False, "result": "OK"})
        self.llm.chat("system", "user")
        self.assertEqual(json.loads(self._call()["environment"]["CLAUDE_CODE_EXTRA_BODY"]),
                         {"thinking": {"type": "disabled"}})
        self.config.claude_model = "claude-sonnet-5-5"  # rejects the setting
        self.llm.chat("system", "user")
        self.assertNotIn("CLAUDE_CODE_EXTRA_BODY", self._call()["environment"])

    def test_unexpected_thinking_is_logged(self) -> None:
        logger = "indefinite_articles.language_model.claude_code"
        for thinking_tokens in (0, 30):
            self._reply({"is_error": False, "result": "OK",
                         "usage": {"output_tokens_details": {"thinking_tokens": thinking_tokens}}})
            with self.subTest(thinking_tokens=thinking_tokens):
                if thinking_tokens:
                    with self.assertLogs(logger, "WARNING") as logs:
                        self.llm.chat("system", "user")
                    self.assertIn("30 thinking tokens", logs.output[0])
                else:
                    with self.assertNoLogs(logger, "WARNING"):
                        self.llm.chat("system", "user")
        with self.assertNoLogs(logger, "WARNING"):
            self.llm.chat("system", "user", thinking=True)

    def test_failures_that_would_repeat_are_unavailable(self) -> None:
        for output, errors in (({"is_error": True, "api_error_status": 401, "result": "Invalid bearer token"}, ""),
                               ({"is_error": True, "api_error_status": 429, "result": "limit reached"}, ""),
                               ({"is_error": True, "api_error_status": None, "result": "limit reached"}, ""),
                               ("", "crashed")):
            with self.subTest(output=output):
                self._reply(output, status=1, errors=errors)
                with self.assertRaises(LLMUnavailable) as caught:
                    self.llm.chat("system", "user")
                self.assertIn(output["result"] if isinstance(output, dict) else errors, str(caught.exception))

    def test_failures_of_one_request_are_not(self) -> None:
        for output in ({"is_error": True, "api_error_status": 400, "result": "prompt is too long"},
                       {"is_error": False, "stop_reason": "refusal", "result": ""},
                       {"is_error": False}):
            with self.subTest(output=output):
                self._reply(output)
                with self.assertRaises(LLMError) as caught:
                    self.llm.chat("system", "user")
                self.assertNotIsInstance(caught.exception, LLMUnavailable)

    def test_missing_program(self) -> None:
        self.config.claude_command = str(self.directory / "absent")
        with self.assertRaisesRegex(LLMUnavailable, "cannot run Claude Code"):
            self.llm.chat("system", "user")

    def test_deadline_stops_a_request(self) -> None:
        self._reply({"result": "late"}, delay=30)
        started = time.monotonic()
        llm = create_llm(self.config, deadline=lambda: time.time() + 0.3)
        with self.assertRaisesRegex(LLMUnavailable, "next digest is due"):
            llm.chat("system", "user")
        self.assertLess(time.monotonic() - started, 10)

    def test_own_copy_is_used_unless_a_command_is_set(self) -> None:
        self.config.claude_command = ""
        self._reply({"result": "OK"})
        with mock.patch.object(ClaudeCodeProgram, "ensure", return_value=self.directory / "claude") as ensure:
            self.assertEqual(self.llm.ping(), "OK")
            ensure.assert_called_once()
            self.config.pull_models = False  # then nothing is downloaded
            with self.assertRaisesRegex(LLMUnavailable, "cannot run Claude Code"):
                self.llm.ping()
            ensure.assert_called_once()

    def test_start_up_updates_our_own_copy(self) -> None:
        with mock.patch.object(ClaudeCodeProgram, "update") as update, \
             mock.patch.object(LLM, "missing_models", return_value=[]):
            self.llm.pull_missing_models()
            update.assert_not_called()
            self.config.claude_command = ""
            self.llm.pull_missing_models()
            update.assert_called_once()

    def test_only_the_embedding_model_is_local(self) -> None:
        self.assertEqual(self.llm.local_models(), [self.config.embedding_model])
        self.assertFalse(self.llm.on_cpu_only())
        self.config.embedding_model = ""
        self.assertEqual(self.llm.local_models(), [])

    def test_config_section(self) -> None:
        (self.directory / "claude-token").write_text("secret\n")
        config = LLMConfig.from_section({"provider": "claude-code", "claude_token_file": "claude-token"},
                                        self.directory)
        self.assertEqual(config.provider, "claude-code")
        self.assertEqual(config.claude_token, "secret")
        self.assertEqual(chat_label(config), "claude-haiku-5-5 through Claude Code")
        self.assertEqual(chat_label(LLMConfig()), "qwen3:14b at http://127.0.0.1:11434/v1")
        with self.assertRaises(ConfigError):
            LLMConfig.from_section({"provider": "claude"}, self.directory)
