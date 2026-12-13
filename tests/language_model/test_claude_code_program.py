import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from indefinite_articles.language_model.claude_code_program import ClaudeCodeProgram
from indefinite_articles.language_model.errors import LLMUnavailable


class ClaudeCodeProgramTests(unittest.TestCase):
    """Downloads from a directory laid out like the release server, through file: URLs."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.releases = Path(temporary.name, "releases")
        self.directory = Path(temporary.name, "state", "claude-code")
        self.program = ClaudeCodeProgram(self.directory, self.releases.as_uri())
        patcher = mock.patch("platform.machine", return_value="x86_64")
        patcher.start()
        self.addCleanup(patcher.stop)

    def _release(self, version: str, content: bytes, checksum: str = "") -> None:
        folder = self.releases / version / "linux-x64"
        folder.mkdir(parents=True)
        (folder / "claude").write_bytes(content)
        checksum = checksum or hashlib.sha256(content).hexdigest()
        (self.releases / version / "manifest.json").write_text(
            json.dumps({"platforms": {"linux-x64": {"checksum": checksum}}}))
        (self.releases / "stable").write_text(version + "\n")

    def test_downloads_once_then_updates(self) -> None:
        self._release("2.1.0", b"first")
        self.assertEqual(self.program.ensure().read_bytes(), b"first")
        self.assertTrue(os.access(self.program.path, os.X_OK))
        self._release("2.1.1", b"second")
        self.assertEqual(self.program.ensure().read_bytes(), b"first")  # only update() looks for a newer one
        self.program.update()
        self.assertEqual(self.program.path.read_bytes(), b"second")
        with mock.patch.object(self.program, "_install", side_effect=AssertionError("downloaded again")):
            self.program.update()

    def test_wrong_checksum_is_not_installed(self) -> None:
        self._release("2.1.0", b"tampered", checksum="0" * 64)
        with self.assertRaisesRegex(LLMUnavailable, "checksum"):
            self.program.ensure()
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_failed_update_keeps_the_installed_copy(self) -> None:
        self._release("2.1.0", b"first")
        self.program.update()
        self._release("2.1.1", b"tampered", checksum="0" * 64)
        with self.assertLogs(level="WARNING"):
            self.program.update()
        self.assertEqual(self.program.path.read_bytes(), b"first")

    def test_unusable_answers(self) -> None:
        with self.assertRaises(LLMUnavailable):  # nothing there
            self.program.update()
        self._release("2.1.0", b"first")
        with mock.patch("platform.machine", return_value="riscv64"), \
             self.assertRaisesRegex(LLMUnavailable, "riscv64"):
            self.program.update()
        (self.releases / "stable").write_text("<html>not a version</html>")
        with self.assertRaisesRegex(LLMUnavailable, "unexpected version"):
            self.program.update()
