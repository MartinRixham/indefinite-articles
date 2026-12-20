"""Theatre and exhibitions in London, from Data Thistle's events API.

Data Thistle (https://api.datathistle.com) needs an access token, and its free plan allows 1000
requests a month of at most 20 events each. Its terms shape what is done here:

* Listings may be kept for 24 hours and must then be refreshed or dropped, so they are
  refreshed every `REFRESH_HOURS`, aren't candidates once older than `MAX_AGE_HOURS`
  (`FRESH`), and are deleted when a refresh no longer has them.
* A program must not visit the links in the data, so the LLM only gets the description.
* The digest must show the logo and links in `CREDITS`.

The API can't search for a tag that contains a space. Many exhibitions are tagged only "visual
art", so they are found by asking for everything without the tags of other kinds of event.
"""

import json
import logging
import re
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from ..storage.database import Database
from . import screening
from .entry import Entry
from .feeds import USER_AGENT
from .screening import Screening

log = logging.getLogger(__name__)

EVENTS_URL = "https://api.datathistle.com/v1/events"
SEARCH_URL = "https://www.google.com/search"  # for the few events without a link
TOWN = "London"
PAGE_SIZE = 20           # the most the API allows
MAX_PAGES = 20           # per search, to protect the monthly quota
MAX_RESPONSE_BYTES = 5 * 1024 * 1024
TIMEOUT = 40
REFRESH_HOURS = 20       # about 20 requests each time, so some 720 a month for both kinds
RETRY_HOURS = 4          # after a failure
MAX_AGE_HOURS = 24
SUMMARY_CHARACTERS = 2000
_EMPHASIS = re.compile(r"(?<!\w)([*_]{1,3})(?=\S)(.+?)(?<=\S)\1(?!\w)")  # in descriptions, which are Markdown
FRESH = f"published >= unixepoch() - {MAX_AGE_HOURS * 3600}"  # SQL condition on `articles`


@dataclass(frozen=True)
class Kind:
    """A kind of event: the searches that find it, each a list of tags ("!" excludes one), and
    which of the events found belong to it."""
    category: str                # shown to the LLM next to the venue
    searches: tuple[str, ...]
    tags: frozenset[str]         # it has at least one of these
    unwanted_tags: frozenset[str]  # and none of these
    unwanted_names: tuple[str, ...] = ()  # regular expressions for the whole name, ignoring case

    def includes(self, event: dict) -> bool:
        tags = set(event["tags"])
        return (event["status"] == "live" and bool(tags & self.tags) and not tags & self.unwanted_tags
                and not any(re.fullmatch(name, event["name"].strip(), re.IGNORECASE) for name in self.unwanted_names))


THEATRE = Kind("Theatre", ("theatre,!stand-up",), frozenset({"theatre"}),
               frozenset({"stand-up", "clubbing", "clubs", "quiz", "tour", "workshops"}))
EXHIBITIONS = Kind(
    "Exhibitions",
    ("exhibition", "exhibitions",
     "!exhibition,!exhibitions,!theatre,!music,!comedy,!film,!clubs,!clubbing,!sport,!books,!kids,!food,!dance,"
     "!activities"),
    frozenset({"exhibition", "exhibitions", "visual art"}),
    frozenset({"tour", "tours", "workshops", "courses", "talks & lectures", "private event"}),
    ("exhibition", "private view", "tour",  # placeholders for a museum's tickets
     "relaxed hours:.*"))                   # repeats an exhibition that is listed itself


@dataclass
class Event:
    """A production or exhibition, and when it is on in the coming days."""
    identifier: str
    name: str
    venue: str
    description: str
    url: str
    closes: datetime | None = None
    screenings: list[Screening] = field(default_factory=list)

    @classmethod
    def parse(cls, event: dict) -> "Event | None":
        """An event of the API's; None if it has no coming performance."""
        now = time.time()
        screenings = []
        for schedule in event["schedules"]:
            for performance in schedule["performances"]:
                start = datetime.fromisoformat(performance["ts"]).timestamp()
                if start > now:
                    venue = schedule["place"]["name"]
                    links = [*(link["url"] for link in performance["links"]), event["website"],
                             f"{SEARCH_URL}?{urllib.parse.urlencode({'q': f'{event['name']} {venue}'})}"]
                    screenings.append(Screening(start, venue, next(filter(_is_web, links))))
        if not screenings:
            return None
        texts = {text["type"]: _EMPHASIS.sub(r"\2", text["description"]).strip() for text in event["descriptions"]}
        ends = [datetime.fromisoformat(schedule["end_ts"]) for schedule in event["schedules"] if schedule["end_ts"]]
        website = event["website"] if _is_web(event["website"]) else screenings[0].url
        # The same site can sell several events; the fragment keeps their addresses apart.
        url = f"{urllib.parse.urldefrag(website).url}#{event['event_id']}"
        return cls(event["event_id"], event["name"].strip(), screenings[0].venue,
                   texts.get("default") or next(iter(texts.values()), ""), url, max(ends, default=None), screenings)

    def entry(self, now: float) -> Entry:
        closes = f"Until {self.closes.day} {self.closes:%B %Y}. " if self.closes else ""
        # Several theatres put on "A Christmas Carol", and one show can be listed twice.
        return Entry(self.url, self.name, (closes + self.description)[:SUMMARY_CHARACTERS], now,
                     identity=f"{self.venue} {self.name}")


def _is_web(url: object) -> bool:
    return isinstance(url, str) and url.startswith(("https://", "http://"))


def _search(token: str, tags: str, days: int, stop: threading.Event | None) -> list[dict]:
    """London's events with the given tags in the next `days` days."""
    until = datetime.now(UTC) + timedelta(days=days)
    events: list[dict] = []
    for page in range(1, MAX_PAGES + 1):
        if stop is not None and stop.is_set():
            raise InterruptedError("the service is stopping")
        query = urllib.parse.urlencode({"town": TOWN, "tags": tags, "max_date": f"{until:%Y-%m-%dT%H:%M:%S}.000Z",
                                        "limit": PAGE_SIZE, "page": page})
        request = urllib.request.Request(f"{EVENTS_URL}?{query}", headers={
            "Authorization": f"Bearer {token}", "Accept": "application/json", "User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            found = json.loads(response.read(MAX_RESPONSE_BYTES))
        events += found
        if len(found) < PAGE_SIZE:
            break
    return events


def _store(database: Database, events: Iterable[Event], kind: Kind, section: str) -> int:
    """Store the events, and drop the section's listings that aren't among them; returns how many were new."""
    now = time.time()
    added = 0
    for event in events:
        entry = event.entry(now)
        added += database.add_article(entry, event.venue, kind.category, section=section)
        database.refresh_listing(entry, section, screening.to_json(event.screenings))
    database.drop_old_listings(section, now)
    database.connection.commit()
    return added


def update(database: Database, token: str, kind: Kind, section: str, days: int,
           stop: threading.Event | None = None) -> int:
    """Bring the stored events of the digest's `section` up to date if they are due for it;
    returns how many were added. `days` is how far ahead events are wanted."""
    state = f"data_thistle_due_{section}"
    started = time.time()
    if started < float(database.get_state(state, "0")):
        return 0
    database.set_state(state, str(started + RETRY_HOURS * 3600))
    try:
        # A day more than wanted, as the listings are used until the next refresh.
        found = [event for tags in kind.searches for event in _search(token, tags, days + 1, stop)]
        events = [parsed for event in found if kind.includes(event) and (parsed := Event.parse(event))]
        added = _store(database, events, kind, section)
    except InterruptedError:
        database.set_state(state, "0")
        return 0
    except (OSError, ValueError, LookupError, TypeError, AttributeError) as error:  # offline, or a changed format
        database.connection.rollback()
        log.warning("Data Thistle's %s listings not updated: %s: %s", section, type(error).__name__, error)
        return 0
    database.set_state(state, str(started + REFRESH_HOURS * 3600))
    log.info("Data Thistle: %d %s listings, %d new", len(events), section, added)
    return added
