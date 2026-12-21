"""The digest's section for exhibitions on in London."""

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


@dataclass
class ExhibitionSettings:
    exhibitions_per_digest: int = 0  # off unless the config file turns it on: it is only of use in London
    exhibition_exploration: int = 1
    max_exhibition_candidates: int = 30  # per day that get LLM scoring
    exhibition_days: int = 14            # only what is on within this many days


class ExhibitionSection:
    """Exhibitions on in London in the coming days, each sent at most once.

    The listings come from Data Thistle and not from feeds, and need its access token.
    """
    name = "exhibitions"
    heading = WHATS_ON_HEADING
    plural = "exhibitions"
    activity = "visit an exhibition"
    settings_type = ExhibitionSettings
    credits = CREDITS

    def fetch(self, config: Config, database: Database, stop: threading.Event | None = None) -> int:
        settings = config.settings(ExhibitionSettings)
        if settings.exhibitions_per_digest <= 0 or not config.data_thistle_token:
            return 0
        return data_thistle.update(database, config.data_thistle_token, data_thistle.EXHIBITIONS, self.name,
                                   settings.exhibition_days, stop)

    def skips(self, entry: Entry) -> bool:
        return False

    def quota(self, config: Config) -> Quota:
        settings = config.settings(ExhibitionSettings)
        return Quota(settings.max_exhibition_candidates, settings.exhibitions_per_digest, settings.exhibition_exploration)

    def wanted(self, config: Config) -> str:
        return f"{data_thistle.FRESH} AND {screening.showing_within(config.settings(ExhibitionSettings).exhibition_days)}"

    def look_up(self, config: Config, database: Database, articles: Sequence[Article],
                stop: threading.Event | None = None) -> int:
        return 0

    def ready(self, config: Config, article: Article) -> bool:
        return True

    def prompt_line(self, article: Article) -> str:
        return ("Format: exhibition on in London; the reader would go out to see it; "
                "judge it by its subject")

    def has_page(self, article: Article) -> bool:
        return False  # Data Thistle's terms forbid programs to visit its links

    def links(self, article: Article) -> list[Link]:
        return []  # the title links to its site, and the description starts with its last day


    def complete(self, config: Config, database: Database, articles: Sequence[Article]) -> list[Article]:
        return list(articles)
