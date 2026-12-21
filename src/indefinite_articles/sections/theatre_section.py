"""The digest's section for plays, musicals and other shows on in London."""

import threading
from collections.abc import Sequence
from dataclasses import dataclass

from ..config import Config
from ..fetching import data_thistle, screening
from ..fetching.entry import Entry
from ..storage.article import Article
from ..storage.database import Database
from .data_thistle_credits import CREDITS
from .section import WHATS_ON_HEADING, Link, Quota

PERFORMANCES_SHOWN = 3  # under each show in the digest


@dataclass
class TheatreSettings:
    theatre_per_digest: int = 0  # off unless the config file turns it on: it is only of use in London
    theatre_exploration: int = 1
    max_theatre_candidates: int = 30  # per day that get LLM scoring
    theatre_days: int = 7             # only what is on within this many days


class TheatreSection:
    """Plays, musicals and other shows on in London in the coming days, each sent at most once.

    The listings come from Data Thistle and not from feeds, and need its access token.
    """
    name = "theatre"
    heading = WHATS_ON_HEADING
    plural = "shows"
    activity = "see a play or musical"
    settings_type = TheatreSettings
    credits = CREDITS

    def fetch(self, config: Config, database: Database, stop: threading.Event | None = None) -> int:
        settings = config.settings(TheatreSettings)
        if settings.theatre_per_digest <= 0 or not config.data_thistle_token:
            return 0
        return data_thistle.update(database, config.data_thistle_token, data_thistle.THEATRE, self.name,
                                   settings.theatre_days, stop)

    def skips(self, entry: Entry) -> bool:
        return False

    def quota(self, config: Config) -> Quota:
        settings = config.settings(TheatreSettings)
        return Quota(settings.max_theatre_candidates, settings.theatre_per_digest, settings.theatre_exploration)

    def wanted(self, config: Config) -> str:
        return f"{data_thistle.FRESH} AND {screening.showing_within(config.settings(TheatreSettings).theatre_days)}"

    def look_up(self, config: Config, database: Database, articles: Sequence[Article],
                stop: threading.Event | None = None) -> int:
        return 0

    def ready(self, config: Config, article: Article) -> bool:
        return True

    def prompt_line(self, article: Article) -> str:
        return ("Format: play, musical or other show on in London; the reader would go out to see it; "
                "judge it by the show itself")

    def has_page(self, article: Article) -> bool:
        return False  # Data Thistle's terms forbid programs to visit its links

    def links(self, article: Article) -> list[Link]:
        return [Link(performance.label, performance.label, performance.url)
                for performance in screening.coming(article)[:PERFORMANCES_SHOWN]]


    def complete(self, config: Config, database: Database, articles: Sequence[Article]) -> list[Article]:
        return list(articles)
