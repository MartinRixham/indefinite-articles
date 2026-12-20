"""The films showing in London's cinemas, from Clusterflick.

Clusterflick (https://clusterflick.com) collects the listings of London's cinemas several times
a day and publishes them as one JSON file per venue, under CC BY 4.0: the digest must credit it.
That licence doesn't cover the synopses in the files, which are The Movie Database's, so they
aren't used. Its documentation asks clients to poll a small file at most once an hour, and to
download the rest only when the release named there has changed.
"""

import json
import logging
import threading
import time
import urllib.parse
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from ..storage.article import Article
from ..storage.database import Database
from .entry import Entry
from .feeds import fetch

log = logging.getLogger(__name__)

SITE = "https://clusterflick.com"
LATEST_URL = f"{SITE}/datasets/latest.json"
INDEX_URL = f"{SITE}/datasets/index.json"
VENUE_TYPE = "Cinema"            # leaves out the pubs, churches and the like that show the odd film
CATEGORY = "Films"               # shown to the LLM next to the director
RELEASE_STATE = "cinema_listings_release"  # key in the `state` table
WORKERS = 4                      # parallel downloads of venues' files
MAX_SCREENINGS = 200             # stored per film, the soonest first
MAX_ACTORS = 6
LONDON = ZoneInfo("Europe/London")


@dataclass(frozen=True)
class Screening:
    """One showing of a film; `time` is when it starts, in epoch seconds."""
    time: float
    venue: str
    url: str          # its booking page
    source: str = ""  # what it is projected from when that is special, e.g. "35mm"

    @property
    def local_start(self) -> datetime:
        return datetime.fromtimestamp(self.time, LONDON)

    @property
    def label(self) -> str:
        """When and where, e.g. "Sat 26 Dec 18:30, Prince Charles Cinema (35mm)"."""
        return f"{self.local_start:%a %d %b %H:%M}, {self.venue}" + (f" ({self.source})" if self.source else "")


@dataclass
class Film:
    """A film and its coming screenings. `identifier` is its number in The Movie Database."""
    identifier: int
    title: str
    year: str = ""
    directors: list[str] = field(default_factory=list)
    actors: list[str] = field(default_factory=list)
    genres: list[str] = field(default_factory=list)
    duration: float | None = None  # in seconds
    screenings: list[Screening] = field(default_factory=list)

    @property
    def url(self) -> str:
        """Its page on Clusterflick, which lists all its screenings."""
        return f"{SITE}/movies/{self.identifier}"

    @property
    def source(self) -> str:
        """What it is stored under as its source: its director, so that ratings teach which
        directors the reader likes, and the digest doesn't fill up with one director's films."""
        return ", ".join(self.directors[:2]) or "Unknown director"

    @property
    def summary(self) -> str:
        parts = []
        if self.directors:
            parts.append(f"Directed by {', '.join(self.directors)}.")
        if self.actors:
            parts.append(f"With {', '.join(self.actors[:MAX_ACTORS])}.")
        if self.genres:
            parts.append(f"{', '.join(self.genres)}.")
        return " ".join(parts)

    def entry(self, now: float) -> Entry:
        title = f"{self.title} ({self.year})" if self.year else self.title
        return Entry(self.url, title, self.summary, now, duration=self.duration)

    def stored_screenings(self) -> str:
        """The JSON for `articles.screenings`: each venue's first screening of each day, which is
        plenty for the digest; a blockbuster has thousands in all."""
        first: dict[tuple[str, str], Screening] = {}
        for screening in sorted(self.screenings, key=lambda screening: screening.time):
            first.setdefault((screening.venue, f"{screening.local_start:%Y-%m-%d}"), screening)
        return json.dumps([asdict(screening) for screening in list(first.values())[:MAX_SCREENINGS]])


def next_screenings(article: Article, limit: int) -> list[Screening]:
    """The film's next screening at each of the `limit` venues that show it soonest."""
    now = time.time()
    by_venue: dict[str, Screening] = {}
    for values in json.loads(article.screenings or "[]"):
        screening = Screening(**values)
        if screening.time > now:
            by_venue.setdefault(screening.venue, screening)  # they are stored soonest first
    return list(by_venue.values())[:limit]


def _add_showings(films: dict[int, Film], showings: list[dict], venue: str, now: float) -> None:
    """Add a venue's coming screenings to `films` (by `Film.identifier`).

    Showings that Clusterflick couldn't match to one film (mystery films, double bills,
    concerts, quizzes) are left out, and so are sold-out screenings.
    """
    for showing in showings:
        match = showing.get("themoviedb")
        if showing["category"] != "movie" or not match:
            continue
        screenings = [
            Screening(performance["time"] / 1000, venue, performance["bookingUrl"],
                      performance["format"].get("source", ""))
            for performance in showing["performances"]
            if performance["time"] / 1000 > now and not performance["status"].get("soldOut")
            and urllib.parse.urlsplit(performance["bookingUrl"]).scheme in ("http", "https")]
        if not screenings:
            continue
        film = films.setdefault(match["id"], Film(match["id"], match["title"], match["releaseDate"][:4]))
        film.screenings += screenings
        overview = showing["overview"]
        film.directors = film.directors or overview["directors"]
        film.actors = film.actors or overview["actors"]
        film.genres = film.genres or overview["categories"]
        film.duration = film.duration or overview.get("duration", 0) / 1000 or None


def _fetch_films(stop: threading.Event | None) -> tuple[list[Film], bool]:
    """The films with coming screenings, and whether every cinema's listings could be read."""
    venues = [venue for venue in json.loads(fetch(INDEX_URL))["venues"].values()
              if venue["type"] == VENUE_TYPE and "data" in venue]

    def fetch_showings(venue: dict) -> list[dict] | None:
        if stop is not None and stop.is_set():
            return None
        try:
            return json.loads(fetch(urllib.parse.urljoin(SITE, venue["data"])))
        except (OSError, ValueError) as error:
            log.debug("listings of %s failed: %s", venue["name"], error)
            return None

    now = time.time()
    films: dict[int, Film] = {}
    failures = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for venue, showings in zip(venues, pool.map(fetch_showings, venues), strict=True):
            if showings is None:
                failures += 1
            else:
                _add_showings(films, showings, venue["name"], now)
    log.info("cinema listings: %d films at %d cinemas, %d cinemas failed", len(films), len(venues) - failures, failures)
    return list(films.values()), not failures


def _store(database: Database, films: Iterable[Film], section: str, complete: bool) -> int:
    """Store the films' screenings, adding films not seen before; returns how many were added.
    With `complete` listings, films that are no longer in them lose their screenings."""
    now = time.time()
    if complete:
        database.clear_screenings(section)
    added = 0
    for film in films:
        added += database.add_article(film.entry(now), film.source, CATEGORY, section=section)
        database.set_screenings(film.url, film.stored_screenings(), now)
    database.connection.commit()
    return added


def update(database: Database, section: str, stop: threading.Event | None = None) -> int:
    """Bring the stored films of the digest's `section` up to date if there are new listings;
    returns how many films were added. If some listings can't be read, the next call tries again."""
    try:
        release = json.loads(fetch(LATEST_URL))["releases"]["data"]["tag"]
        if release == database.get_state(RELEASE_STATE):
            return 0
        films, complete = _fetch_films(stop)
        added = _store(database, films, section, complete)
    except (OSError, ValueError, LookupError, TypeError, AttributeError) as error:  # offline, or a changed format
        database.connection.rollback()
        log.warning("cinema listings not updated: %s: %s", type(error).__name__, error)
        return 0
    if complete:
        database.set_state(RELEASE_STATE, release)
    return added
