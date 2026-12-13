"""Downloads the Claude Code program and keeps it up to date.

Does what https://claude.ai/install.sh does, without running a script: look up the stable
version, download the program for this machine and check its published SHA-256."""

import hashlib
import json
import logging
import os
import platform
import re
import tempfile
import threading
import urllib.request
from pathlib import Path

from .errors import LLMUnavailable

log = logging.getLogger(__name__)

DOWNLOAD_URL = "https://downloads.claude.ai/claude-code-releases"
TIMEOUT = 60.0  # seconds without data
CHUNK_BYTES = 1 << 20
_ARCHITECTURES = {"x86_64": "x64", "aarch64": "arm64"}


class ClaudeCodeProgram:
    """The copy of Claude Code in `directory`."""

    def __init__(self, directory: str | os.PathLike, download_url: str = DOWNLOAD_URL):
        self.path = Path(directory).absolute() / "claude"
        self._version_path = self.path.with_name("version")
        self._download_url = download_url
        self._lock = threading.Lock()  # the ranking and inbox threads can both need it first

    def ensure(self) -> Path:
        """The program's path, after downloading it if it isn't there yet."""
        with self._lock:
            if not self.path.is_file():
                self._update()
        return self.path

    def update(self) -> None:
        """Download the stable version unless that is the one already here. If that fails,
        an older copy is kept and used; without one, raises LLMUnavailable."""
        with self._lock:
            try:
                self._update()
            except LLMUnavailable as error:
                if not self.path.is_file():
                    raise
                log.warning("keeping the installed Claude Code: %s", error)

    def _update(self) -> None:
        try:
            version = self._read("stable").decode().strip()
            # It becomes part of a URL, so refuse anything else (an error page, say).
            if not re.fullmatch(r"\d+\.\d+\.\d+(-[\w.]+)?", version):
                raise LLMUnavailable(f"cannot download Claude Code: unexpected version {version[:50]!r}")
            if self.path.is_file() and self._installed_version() == version:
                return
            architecture = _ARCHITECTURES.get(platform.machine())
            if architecture is None:
                raise LLMUnavailable(f"Claude Code isn't available for {platform.machine()}")
            manifest = json.loads(self._read(f"{version}/manifest.json"))
            checksum = manifest["platforms"][f"linux-{architecture}"]["checksum"]
            log.info("downloading Claude Code %s", version)
            self._install(f"{version}/linux-{architecture}/claude", checksum)
            self._version_path.write_text(version)
            log.info("installed Claude Code %s in %s", version, self.path)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise LLMUnavailable(f"cannot download Claude Code: {error!r}") from None

    def _installed_version(self) -> str:
        try:
            return self._version_path.read_text()
        except OSError:
            return ""

    def _read(self, name: str) -> bytes:
        with urllib.request.urlopen(f"{self._download_url}/{name}", timeout=TIMEOUT) as response:
            return response.read()

    def _install(self, name: str, checksum: str) -> None:
        """Download to a temporary file and move it into place only if the checksum matches,
        so `path` is always a complete, verified program, even while requests are using it."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix="download-", delete=False) as partial:
            try:
                with urllib.request.urlopen(f"{self._download_url}/{name}", timeout=TIMEOUT) as response:
                    while chunk := response.read(CHUNK_BYTES):
                        digest.update(chunk)
                        partial.write(chunk)
                partial.close()
                if digest.hexdigest() != checksum:
                    raise LLMUnavailable("cannot download Claude Code: the checksum doesn't match")
                os.chmod(partial.name, 0o755)
                os.replace(partial.name, self.path)
            except BaseException:
                os.unlink(partial.name)
                raise
