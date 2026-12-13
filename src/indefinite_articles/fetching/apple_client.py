"""Client for Apple's public iTunes Search API."""

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from .apple_show import AppleEpisode, AppleShow, audio_key_of, episode_title_key
from .feeds import USER_AGENT

SEARCH_URL = "https://itunes.apple.com/search"
LOOKUP_URL = "https://itunes.apple.com/lookup"
REQUEST_INTERVAL = 3.5          # seconds between requests; Apple allows about 20 a minute
MAX_RESPONSE_BYTES = 5 * 1024 * 1024
TIMEOUT = 20


class AppleRefused(Exception):
    """Apple turned a request down (rate limit or block): stop asking for now."""


def _episode_link(track_view_url: str) -> str:
    """Apple's episode page URL without its `uo` tracking parameter."""
    parts = urllib.parse.urlsplit(track_view_url)
    query = urllib.parse.urlencode([(key, value) for key, value in urllib.parse.parse_qsl(parts.query)
                                    if key != "uo"])
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, query, ""))


class AppleClient:
    """Requests to the iTunes Search API, spaced out to stay within Apple's rate limit."""

    def __init__(self, stop: threading.Event | None):
        self._stop = stop
        self._last_request = -REQUEST_INTERVAL

    def get(self, url: str, parameters: dict[str, str]) -> list[dict]:
        """The `results` of a request; raises `AppleRefused` on HTTP 403 or 429."""
        wait = self._last_request + REQUEST_INTERVAL - time.monotonic()
        if wait > 0:
            if self._stop is not None:
                self._stop.wait(wait)
            else:
                time.sleep(wait)
        request = urllib.request.Request(f"{url}?{urllib.parse.urlencode(parameters)}",
                                         headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                data = response.read(MAX_RESPONSE_BYTES)
        except urllib.error.HTTPError as error:
            error.close()
            if error.code in (403, 429):
                raise AppleRefused(f"HTTP {error.code}") from None
            raise
        finally:
            self._last_request = time.monotonic()
        answer = json.loads(data)
        results = answer.get("results") if isinstance(answer, dict) else None
        return results if isinstance(results, list) else []

    def show(self, collection_id: str) -> AppleShow:
        # Without `sort=recent` Apple can answer from a stale cache that lacks the last day's episodes.
        results = self.get(LOOKUP_URL, {"id": collection_id, "media": "podcast", "entity": "podcastEpisode",
                                        "limit": "200", "sort": "recent"})
        episodes = [AppleEpisode(episode_title_key(str(result.get("trackName") or "")),
                                 audio_key_of(str(result.get("episodeUrl") or "")),
                                 _episode_link(str(result["trackViewUrl"])))
                    for result in results
                    if result.get("kind") == "podcast-episode" and result.get("trackViewUrl")]
        return AppleShow(collection_id, episodes)

    def search(self, term: str) -> list[dict]:
        """The shows Apple finds for `term`."""
        return self.get(SEARCH_URL, {"media": "podcast", "entity": "podcast", "limit": "10", "term": term})
