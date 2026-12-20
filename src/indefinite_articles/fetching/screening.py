"""When and where a film or a play is on, as stored in `articles.screenings`."""

import json
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from ..storage.article import Article

MAX_SCREENINGS = 200  # stored per article, the soonest first
LONDON = ZoneInfo("Europe/London")


@dataclass(frozen=True)
class Screening:
    """One showing of a film, performance of a play or day of an exhibition; `time` is when it
    starts, in epoch seconds."""
    time: float
    venue: str
    url: str          # its booking page
    source: str = ""  # what a film is projected from when that is special, e.g. "35mm"

    @property
    def local_start(self) -> datetime:
        return datetime.fromtimestamp(self.time, LONDON)

    @property
    def label(self) -> str:
        """When and where, e.g. "Sat 26 Dec 18:30, Prince Charles Cinema (35mm)". Midnight, in
        London or UTC, stands for an unknown time and is left out."""
        start = self.local_start
        in_utc = datetime.fromtimestamp(self.time, UTC)
        known = "00:00" not in (f"{start:%H:%M}", f"{in_utc:%H:%M}")
        when = f"{start:%a %d %b %H:%M}" if known else f"{start:%a %d %b}"
        return f"{when}, {self.venue}" + (f" ({self.source})" if self.source else "")


def to_json(screenings: Iterable[Screening]) -> str:
    """The value of `articles.screenings`."""
    ordered = sorted(screenings, key=lambda screening: screening.time)
    return json.dumps([asdict(screening) for screening in ordered[:MAX_SCREENINGS]])


def coming(article: Article) -> list[Screening]:
    """The article's screenings that haven't started yet, soonest first."""
    now = time.time()
    screenings = [Screening(**values) for values in json.loads(article.screenings or "[]")]
    return [screening for screening in screenings if screening.time > now]


def showing_within(days: int) -> str:
    """The SQL condition on `articles` for having a screening in the next `days` days."""
    return ("EXISTS (SELECT 1 FROM json_each(articles.screenings) AS screening WHERE "
            f"screening.value ->> 'time' BETWEEN unixepoch() AND unixepoch() + {days * 86400})")
