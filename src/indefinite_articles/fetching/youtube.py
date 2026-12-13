"""Details of YouTube videos that the feeds leave out: the length, and whether it is a live stream.

They are read from the video's page. It is a big page, so only videos that may go in the
digest are looked up, one after another.
"""

import json
import logging
import threading
import urllib.error
from collections.abc import Iterable
from dataclasses import dataclass

from ..storage.article import Article
from ..storage.database import Database
from .feeds import fetch

log = logging.getLogger(__name__)

TIMEOUT = 20
DETAILS_MARKER = '"videoDetails":'  # in the page's scripts, followed by a JSON object
REFUSALS = (401, 403, 429)          # HTTP statuses that the next request would get too
MAX_FAILURES_IN_A_ROW = 10          # then YouTube is probably showing us something else than its pages


@dataclass(frozen=True)
class VideoDetails:
    """`duration` is in seconds, None for a stream that hasn't ended. `live_stream` is also
    true for a coming stream and for the recording of a past one."""
    duration: float | None
    live_stream: bool

    @classmethod
    def parse(cls, page: str) -> "VideoDetails":
        """The details in a video's page; raises ValueError if it has none (e.g. a removed video)."""
        _, marker, rest = page.partition(DETAILS_MARKER)
        if not marker:
            raise ValueError("no video details in the page")
        details, _ = json.JSONDecoder().raw_decode(rest)
        if not isinstance(details, dict) or "lengthSeconds" not in details:
            raise ValueError("no length in the video details")
        return cls(float(details["lengthSeconds"]) or None, bool(details.get("isLiveContent")))


def add_details(database: Database, videos: Iterable[Article], stop: threading.Event | None = None) -> int:
    """Look up and store the details of those `videos` (YouTube pages) that don't have them yet;
    returns how many were found. The others are tried again the next time."""
    wanted = [article for article in videos if article.live_stream is None]
    found = failures = 0
    for article in wanted:
        if stop is not None and stop.is_set():
            break
        try:
            details = VideoDetails.parse(fetch(article.url, TIMEOUT).decode("utf-8", errors="replace"))
        except (OSError, ValueError) as error:
            log.debug("YouTube lookup of %s failed: %s", article.url, error)
            failures += 1
            refused = isinstance(error, urllib.error.HTTPError) and error.code in REFUSALS
            if refused or failures >= MAX_FAILURES_IN_A_ROW:
                log.warning("YouTube lookups stopped, the rest are left for later: %s", error)
                break
            continue
        failures = 0
        database.set_video_details(article.id, details)
        database.connection.commit()  # don't hold the write lock while waiting for the next page
        found += 1
    if wanted:
        log.info("YouTube: found the length of %d of %d videos", found, len(wanted))
    return found
