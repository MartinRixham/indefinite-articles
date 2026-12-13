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

import logging
import sqlite3
import threading
import time
import urllib.parse
from collections.abc import Iterable

from ..config import Config
from ..storage.article import Article
from ..storage.database import Database
from .apple_client import AppleClient, AppleRefused
from .apple_show import AppleShow

log = logging.getLogger(__name__)

RECHECK_SECONDS = 7 * 86400     # before looking again for a feed Apple didn't have
NAME_MATCHES_TRIED = 2          # similarly named shows checked for shared episodes
VALIDATION_EPISODES = 20        # of the feed's stored episodes, looked for in a same-name show
TIME_BUDGET = 60                # seconds of lookups before the digest goes out without the rest


def _normal_feed_url(url: str) -> str:
    """A feed URL without its scheme, `www.` or trailing slash, lowercased, for comparing."""
    parts = urllib.parse.urlsplit(url.strip().lower())
    query = f"?{parts.query}" if parts.query else ""
    return parts.netloc.removeprefix("www.") + parts.path.rstrip("/") + query


def _find_show(client: AppleClient, database: Database, feed_url: str, state: sqlite3.Row,
               fallback_title: str) -> AppleShow | None:
    """The feed's show on Apple Podcasts, searched for by title; records the result in `feeds`."""
    title = state["title"] or fallback_title
    terms = [title]
    if fallback_title.strip() and fallback_title.strip().casefold() != title.strip().casefold():
        terms.append(fallback_title)
    results: list[dict] = []
    for term in terms:
        found = client.search(term)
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


def _show_for(client: AppleClient, database: Database, feed_url: str, state: sqlite3.Row | None,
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
    client = AppleClient(stop)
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
