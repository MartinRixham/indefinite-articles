"""Apple Podcasts links for the podcast episodes picked for the digest, from Apple's public iTunes Search API.

A feed is matched to an Apple Podcasts show by searching for its title and, if that doesn't
turn up the feed, for its name in the OPML (Apple's search for "The Documentary Podcast" misses
the BBC's show, while "BBC The Documentary" finds it). A result with the same feed URL is taken; otherwise a result with the same name, or else one whose name contains
the feed's title (a show's website feed is often called "Latent Space" while Apple lists
"Latent Space: The AI Engineer Podcast"), is taken only if some of the feed's episodes are
also among that show's episodes, because unrelated shows share names.
The show's id is kept in the `feeds` table, so the search runs once per feed (and again
after `RECHECK_SECONDS` for feeds Apple didn't have). Each episode is then found among
the show's newest episodes by its audio URL or title. The lookup runs as the digest is sent,
for its few episodes only, so Apple learns only which podcasts you are sent, and a new
episode has had as long as possible to appear (Apple lists them some hours after they come out).
Feeds and Apple often disagree on both: Apple's audio URL can have another path prefix
(libsyn's `/secure/`, a tracking redirect) and query parameters, and its title can lack the
feed's episode number ("538: Hedgehog of Antennas" against "Hedgehog of Antennas"), so audio
URLs are compared by their last two path segments and titles without a leading episode number.
"""

import json
import logging
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass

from ..config import Config
from ..storage.article import Article, title_key
from ..storage.database import Database
from .feeds import USER_AGENT

log = logging.getLogger(__name__)

SEARCH_URL = "https://itunes.apple.com/search"
LOOKUP_URL = "https://itunes.apple.com/lookup"
REQUEST_INTERVAL = 3.5          # seconds between requests; Apple allows about 20 a minute
RECHECK_SECONDS = 7 * 86400     # before looking again for a feed Apple didn't have
NAME_MATCHES_TRIED = 2          # similarly named shows checked for shared episodes
VALIDATION_EPISODES = 20        # of the feed's stored episodes, looked for in a same-name show
MAX_RESPONSE_BYTES = 5 * 1024 * 1024
TIMEOUT = 20
TIME_BUDGET = 60                # seconds of lookups before the digest goes out without the rest


# A leading episode number: "538: ", "#12 - ", "Ep. 7 | ", "Episode 41. ".
EPISODE_NUMBER = re.compile(r"^\s*(?:(?:episode|ep)\.?\s*)?#?\d+\s*[:.|\-\u2013\u2014]\s*", re.IGNORECASE)


def _episode_title_key(title: str) -> str:
    """The title's `title_key` without a leading episode number."""
    return title_key(EPISODE_NUMBER.sub("", title, count=1))


def _audio_key(url: str) -> str:
    """An audio URL's last two path segments, lowercased, ignoring its host, other path and query;
    with the host when the path is shorter, since a lone file name like `1.mp3` says little."""
    parts = urllib.parse.urlsplit(url.strip().lower())
    segments = [segment for segment in parts.path.split("/") if segment]
    if not segments:
        return ""
    if len(segments) < 2:
        segments.insert(0, parts.netloc.removeprefix("www."))
    return "/".join(segments[-2:])


class AppleRefused(Exception):
    """Apple turned a request down (rate limit or block): stop asking for now."""


@dataclass(frozen=True)
class AppleEpisode:
    title_key: str      # `_episode_title_key` of the title
    audio_key: str      # `_audio_key` of the audio URL
    link: str


@dataclass
class AppleShow:
    """A show on Apple Podcasts and its newest episodes."""
    collection_id: str
    episodes: list[AppleEpisode]

    def link_for(self, article: Article) -> str:
        """The Apple Podcasts link of the article's episode, or '' if Apple doesn't list it."""
        key = _episode_title_key(article.title)
        audio = _audio_key(article.audio_url or "")
        for episode in self.episodes:
            if (audio and episode.audio_key == audio) or (key and episode.title_key == key):
                return episode.link
        return ""

    def shares_episodes_with(self, articles: Iterable[Article]) -> bool:
        return any(self.link_for(article) for article in articles)


def _normal_feed_url(url: str) -> str:
    """A feed URL without its scheme, `www.` or trailing slash, lowercased, for comparing."""
    parts = urllib.parse.urlsplit(url.strip().lower())
    query = f"?{parts.query}" if parts.query else ""
    return parts.netloc.removeprefix("www.") + parts.path.rstrip("/") + query


def _episode_link(track_view_url: str) -> str:
    """Apple's episode page URL without its `uo` tracking parameter."""
    parts = urllib.parse.urlsplit(track_view_url)
    query = urllib.parse.urlencode([(key, value) for key, value in urllib.parse.parse_qsl(parts.query)
                                    if key != "uo"])
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, query, ""))


class _Client:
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
        episodes = [AppleEpisode(_episode_title_key(str(result.get("trackName") or "")),
                                 _audio_key(str(result.get("episodeUrl") or "")),
                                 _episode_link(str(result["trackViewUrl"])))
                    for result in results
                    if result.get("kind") == "podcast-episode" and result.get("trackViewUrl")]
        return AppleShow(collection_id, episodes)


def _find_show(client: _Client, database: Database, feed_url: str, state: sqlite3.Row,
               fallback_title: str) -> AppleShow | None:
    """The feed's show on Apple Podcasts, searched for by title; records the result in `feeds`."""
    title = state["title"] or fallback_title
    terms = [title]
    if fallback_title.strip() and fallback_title.strip().casefold() != title.strip().casefold():
        terms.append(fallback_title)
    results: list[dict] = []
    for term in terms:
        found = client.get(SEARCH_URL, {"media": "podcast", "entity": "podcast", "limit": "10", "term": term})
        for result in found:
            if result.get("collectionId") and _normal_feed_url(str(result.get("feedUrl") or "")) == \
                    _normal_feed_url(feed_url):
                show = client.show(str(result["collectionId"]))
                database.set_feed_apple_id(feed_url, show.collection_id)
                return show
        results.extend(found)
    wanted = title.strip().casefold()
    same_name = []
    similar_name = []
    seen: set[str] = set()
    for result in results:
        if str(result.get("collectionId")) in seen:
            continue
        seen.add(str(result.get("collectionId")))
        name = str(result.get("collectionName") or "").strip().casefold()
        if not result.get("collectionId") or not wanted:
            continue
        if name == wanted:
            same_name.append(result)
        elif wanted in name:
            similar_name.append(result)
    known = database.feed_episodes(feed_url, VALIDATION_EPISODES)
    for result in (same_name + similar_name)[:NAME_MATCHES_TRIED]:
        show = client.show(str(result["collectionId"]))
        if show.shares_episodes_with(known):
            database.set_feed_apple_id(feed_url, show.collection_id)
            return show
    database.set_feed_apple_id(feed_url, "")
    log.info("podcast feed %s not found on Apple Podcasts", feed_url)
    return None


def _show_for(client: _Client, database: Database, feed_url: str, state: sqlite3.Row | None,
              fallback_title: str) -> AppleShow | None:
    if state is None:
        return None  # the feed's fetch was never recorded: nothing to search with
    apple_id = state["apple_id"]
    if apple_id:
        return client.show(apple_id)
    if apple_id == "" and time.time() - (state["apple_checked_at"] or 0) < RECHECK_SECONDS:
        return None
    return _find_show(client, database, feed_url, state, fallback_title)


def add_links(config: Config, database: Database, episodes: Iterable[Article],
              stop: threading.Event | None = None) -> dict[int, str]:
    """Find Apple Podcasts links for the given episodes (the digest's picks) that don't have one,
    store them, and return them by article id.

    Gives up after `TIME_BUDGET` seconds, since the digest waits for it.
    """
    if not config.apple_podcasts_links:
        return {}
    by_feed: dict[str, list[Article]] = {}
    for article in episodes:
        if article.is_podcast and not article.apple_url and article.feed_url:
            by_feed.setdefault(article.feed_url, []).append(article)
    if not by_feed:
        return {}
    client = _Client(stop)
    states = database.feed_states()
    started = time.monotonic()
    found: dict[int, str] = {}
    for feed_url, articles in by_feed.items():
        if stop is not None and stop.is_set():
            break
        if time.monotonic() - started > TIME_BUDGET:
            log.warning("Apple Podcasts lookups took over %ds; sending the rest without links", TIME_BUDGET)
            break
        try:
            show = _show_for(client, database, feed_url, states.get(feed_url), articles[0].source)
        except AppleRefused as error:
            log.warning("Apple Podcasts refused a lookup (%s); sending without links", error)
            break
        except (OSError, ValueError) as error:  # network trouble or a garbled answer
            log.debug("Apple Podcasts lookup for %s failed: %s", feed_url, error)
            continue
        finally:
            database.connection.commit()
        if show is None:
            continue
        for article in articles:
            link = show.link_for(article)
            if link:
                database.set_apple_url(article.id, link)
                found[article.id] = link
        database.connection.commit()
    log.info("Apple Podcasts links: found %d for %d episodes", len(found),
             sum(len(articles) for articles in by_feed.values()))
    return found
