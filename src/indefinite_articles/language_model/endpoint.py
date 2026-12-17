"""HTTP requests to an OpenAI-compatible API, such as Ollama's or llama.cpp's."""

import http.client
import json
import time
import urllib.parse

from .errors import LLMError, LLMUnavailable
from .sent_request import SentRequest
from .wait_limits import WaitLimits


class Endpoint:
    """Sends requests to the API at `base_url`, cutting off those that stall (see `WaitLimits`)."""

    def __init__(self, base_url: str, api_key: str, waits: WaitLimits):
        self.base_url = base_url
        self.api_key = api_key
        self.waits = waits

    def send(self, path: str, body: dict, kind: str, native: bool = False) -> SentRequest:
        """POST `body` and wait for the response headers. `native` requests go to
        Ollama's own API, at the server root rather than under /v1."""
        parts = urllib.parse.urlsplit(self.base_url)
        if not parts.hostname:
            raise LLMError(f"base_url has no host: {self.base_url!r}")
        base_path = parts.path.removesuffix("/v1") if native else parts.path
        cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        limit = self.waits.limit(kind)
        connection = cls(parts.hostname, parts.port, timeout=limit.seconds)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            connection.request("POST", base_path + path, body=json.dumps(body).encode(), headers=headers)
            # Our own reference: http.client drops connection.sock when the server will close.
            stream_socket = connection.sock
            response = connection.getresponse()
        except TimeoutError:
            connection.close()
            raise self.waits.stalled(kind, limit) from None
        except OSError as error:
            connection.close()
            raise LLMUnavailable(f"cannot reach LLM at {self.base_url}: {error}") from None
        if response.status >= 400:
            detail = response.read(500).decode(errors="replace")
            connection.close()
            raise LLMError(f"LLM HTTP {response.status}: {detail}")
        return SentRequest(connection, stream_socket, response, limit)

    def post(self, path: str, body: dict, kind: str) -> dict:
        """POST and read a whole JSON response (no progress to watch until it's done)."""
        started = time.monotonic()
        sent = self.send(path, body, kind)
        try:
            data = json.loads(sent.response.read())
        except TimeoutError:
            raise self.waits.stalled(kind, sent.limit) from None
        except OSError as error:
            raise LLMUnavailable(f"connection to LLM lost: {error}") from None
        except ValueError:
            raise LLMError("LLM returned invalid JSON") from None
        finally:
            sent.close()
        self.waits.observe(kind, time.monotonic() - started)
        return data

    def stream(self, path: str, body: dict, purpose: str) -> str:
        """POST a streaming chat request and return the generated text.

        The wait for the first token (prompt processing, maybe loading the model) and
        the gaps between tokens are timed separately, as "first <purpose>" and "gap".
        The first-token wait is learned per purpose because it grows with the prompt:
        a long scoring prompt can take many times longer than a short one, so a limit
        learned from short prompts would cut it off. The gap between tokens doesn't
        depend on the prompt, so it is shared."""
        started = time.monotonic()
        kind = f"first {purpose}"
        sent = self.send(path, {**body, "stream": True}, kind)
        response, limit = sent.response, sent.limit
        try:
            if "text/event-stream" not in (response.getheader("Content-Type") or ""):
                data = json.loads(response.read())  # server ignored "stream"
                self.waits.observe(kind, time.monotonic() - started)
                return _message_text(data)
            parts, last = [], started
            while True:
                line = response.readline()
                if not line:  # closed before [DONE]: don't pass on a cut-off answer
                    raise LLMUnavailable("LLM closed the connection mid-answer")
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue  # blank separators and ": keep-alive" comments
                now = time.monotonic()
                self.waits.observe(kind, now - last)
                last = now
                kind = "gap"
                limit = self.waits.limit(kind)
                sent.stream_socket.settimeout(limit.seconds)
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                event = json.loads(payload)
                if "error" in event:
                    raise LLMError(f"LLM error: {str(event['error'])[:300]}")
                try:
                    parts.append(event["choices"][0]["delta"].get("content") or "")
                except (KeyError, IndexError, TypeError, AttributeError):
                    pass  # e.g. a final usage-only event
            return "".join(parts)
        except TimeoutError:
            raise self.waits.stalled(kind, limit) from None
        except OSError as error:
            raise LLMUnavailable(f"connection to LLM lost: {error}") from None
        except ValueError:
            raise LLMError("LLM returned invalid JSON") from None
        finally:
            sent.close()


def _message_text(data: dict) -> str:
    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        raise LLMError(f"unexpected LLM response: {str(data)[:300]}") from None
