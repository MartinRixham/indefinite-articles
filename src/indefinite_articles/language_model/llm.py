"""The client the pipeline uses for chat requests and embeddings.

Chat requests go to the chat client of the configured provider (see `provider.py`).
Embeddings go to the local OpenAI-compatible server at `base_url`: Ollama
(http://127.0.0.1:11434/v1) or llama.cpp's llama-server (http://127.0.0.1:8080/v1), both
of which are packaged in Fedora.
"""

import json
import logging
import re
import time
import urllib.request
from typing import Any

from ..llm_config import LLMConfig
from .chat_client import ChatClient
from .endpoint import Endpoint
from .errors import LLMError, LLMUnavailable
from .wait_limits import WaitLimits

log = logging.getLogger(__name__)

PULL_PROGRESS_SECONDS = 30.0  # how often to log the progress of a model download


class LLM:
    def __init__(self, config: LLMConfig, waits: WaitLimits, chat_client: ChatClient):
        """Chat requests go to `chat_client`, embeddings and Ollama's own requests to the
        local server at `base_url`; both are timed with `waits`. Use `provider.create_llm`
        to build one."""
        self.config = config
        self.waits = waits
        self.chat_client = chat_client
        self.endpoint = Endpoint(config.base_url, config.api_key, waits)

    def slowest_waits(self) -> dict[str, float]:
        """The longest silence seen so far for each kind of wait, in seconds (a copy)."""
        return self.waits.slowest()

    def embed(self, texts: list[str], purpose: str = "texts") -> list[list[float]]:
        """Embedding vectors for `texts`, using the configured embedding model.

        `purpose` names the kind of request, so that its timeout is learned from similar
        requests: a batch of articles takes far longer than a few short phrases."""
        if not self.config.embedding_model:
            raise LLMError("no embedding_model configured")
        data = self.endpoint.post("/embeddings", {
            "model": self.config.embedding_model,
            "input": [self.config.embedding_prefix + text for text in texts],
        }, f"embed {purpose}")
        try:
            items = sorted(data["data"], key=lambda item: item.get("index", 0))
            vectors = [item["embedding"] for item in items]
        except (KeyError, TypeError):
            raise LLMError(f"unexpected embeddings response: {str(data)[:300]}") from None
        if len(vectors) != len(texts):
            raise LLMError("embeddings response has the wrong number of vectors")
        return vectors

    def chat(self, system: str, user: str, json_mode: bool = False, purpose: str = "chat",
             thinking: bool = False) -> str:
        """The model's answer. `purpose` names the kind of request, so that its
        first-token timeout is learned from requests with prompts of similar size.
        `thinking` lets a reasoning model (qwen3 and the like) think before answering;
        only the answer is returned. `json_mode` asks for JSON; a chat client that can't
        enforce it relies on the prompt asking for it."""
        return self.chat_client.chat(system, user, json_mode, purpose, thinking)

    def chat_json(self, system: str, user: str, purpose: str = "chat") -> Any:
        text = self.chat(system, user, json_mode=True, purpose=purpose)
        try:
            return _extract_json(text)
        except ValueError:
            log.debug("bad JSON from LLM: %r", text[:1000])
            raise LLMError("LLM did not return valid JSON") from None

    def ping(self) -> str:
        return self.chat("Reply with the single word OK.", "Are you there?")

    def _ollama_models(self, path: str) -> list[dict]:
        """The "models" list from one of Ollama's own GET endpoints (/api/ps, /api/tags)."""
        url = self.config.base_url.removesuffix("/v1") + path
        with urllib.request.urlopen(url, timeout=self.waits.limit("status").seconds) as response:
            return json.load(response)["models"]

    def on_cpu_only(self) -> bool:
        """True if Ollama has the chat model loaded with nothing in GPU memory."""
        if not self.chat_client.local_model:
            return False  # the chat model doesn't run here
        try:
            models = self._ollama_models("/api/ps")
        except Exception:  # not Ollama (e.g. llama.cpp) or unreachable: can't tell
            return False
        names = {self.chat_client.local_model, self.chat_client.local_model + ":latest"}
        return any(model.get("name") in names and not model.get("size_vram") for model in models)

    def local_models(self) -> list[str]:
        """The configured models that the local server runs."""
        names = (self.chat_client.local_model, self.config.embedding_model)
        return list(dict.fromkeys(name for name in names if name))

    def missing_models(self) -> list[str] | None:
        """The models from `local_models` that Ollama hasn't downloaded,
        or None if that can't be told (not Ollama, or unreachable)."""
        try:
            installed = {model.get("name") for model in self._ollama_models("/api/tags")}
        except Exception:
            return None
        return [name for name in self.local_models() if not {name, name + ":latest"} & installed]

    def pull_missing_models(self) -> None:
        """Have Ollama download any configured model it doesn't have yet. Does nothing
        when the server isn't Ollama. Also updates the `chat_client`.
        Raises LLMError if a download fails."""
        self.chat_client.update()
        for name in self.missing_models() or []:
            self.pull(name)

    def pull(self, name: str) -> None:
        """Have Ollama download the model `name`, logging its progress."""
        log.info("Ollama doesn't have %s; downloading it", name)
        kind = "pull"
        started = time.monotonic()
        sent = self.endpoint.send("/api/pull", {"model": name}, kind, native=True)
        limit = sent.limit
        last, last_logged, last_status = started, started, ""
        try:
            while True:
                line = sent.response.readline()
                if not line:
                    raise LLMUnavailable(f"Ollama closed the connection while downloading {name}")
                now = time.monotonic()
                self.waits.observe(kind, now - last)
                last = now
                limit = self.waits.limit(kind)
                sent.stream_socket.settimeout(limit.seconds)
                if not line.strip():
                    continue
                event = json.loads(line)
                if "error" in event:
                    raise LLMError(f"downloading {name} failed: {str(event['error'])[:300]}")
                status = str(event.get("status", ""))
                if status == "success":
                    log.info("downloaded %s in %.0fs", name, now - started)
                    return
                total, completed = event.get("total"), event.get("completed")
                if total and completed is not None:  # one line per chunk: log now and then
                    if now - last_logged >= PULL_PROGRESS_SECONDS:
                        log.info("downloading %s: %d%% of %.1f GB", name, 100 * completed // total, total / 1e9)
                        last_logged = now
                elif status != last_status:
                    log.info("downloading %s: %s", name, status)
                last_status = status
        except TimeoutError:
            raise self.waits.stalled(kind, limit) from None
        except OSError as error:
            raise LLMUnavailable(f"connection to Ollama lost while downloading {name}: {error}") from None
        except ValueError:
            raise LLMError("Ollama returned invalid JSON") from None
        finally:
            sent.close()


def _extract_json(text: str):
    """Parse JSON from model output, tolerating code fences and surrounding prose."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for opener, close in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(close)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON found")
