"""The digest's section for films showing in London."""

import threading
from collections.abc import Sequence
from dataclasses import dataclass

from ..config import Config
from ..fetching import cinema_listings, screening
from ..fetching.entry import Entry
from ..storage.article import Article
from ..storage.database import Database
from .section import WHATS_ON_HEADING, Link, Quota

SCREENINGS_SHOWN = 3  # under each film in the digest


@dataclass
class FilmSettings:
    films_per_digest: int = 0      # off unless the config file turns it on: it is only of use in London
    film_exploration: int = 1
    max_film_candidates: int = 30  # films per day that get LLM scoring
    film_days: int = 7             # only films showing within this many days


class FilmSection:
    """Films that London's cinemas are showing in the coming days, each sent at most once.

    They come from Clusterflick's listings and not from feeds. Its licence (CC BY 4.0) asks for
    the credit.
    """
    name = "films"
    heading = WHATS_ON_HEADING
    plural = "films"
    activity = "see a film at the cinema"
    settings_type = FilmSettings
    credits = (Link("Screening data from Clusterflick (CC BY 4.0)", "Screening data from Clusterflick (CC BY 4.0)",
                    "https://clusterflick.com"),)

    def fetch(self, config: Config, database: Database, stop: threading.Event | None = None) -> int:
        if config.settings(FilmSettings).films_per_digest <= 0:
            return 0
        return cinema_listings.update(database, self.name, stop)

    def skips(self, entry: Entry) -> bool:
        return False

    def quota(self, config: Config) -> Quota:
        settings = config.settings(FilmSettings)
        return Quota(settings.max_film_candidates, settings.films_per_digest, settings.film_exploration)

    def wanted(self, config: Config) -> str:
        return screening.showing_within(config.settings(FilmSettings).film_days)

    def look_up(self, config: Config, database: Database, articles: Sequence[Article],
                stop: threading.Event | None = None) -> int:
        return 0

    def ready(self, config: Config, article: Article) -> bool:
        return True

    def prompt_line(self, article: Article) -> str:
        # The summary, which follows, has the credits and the synopsis.
        return ("Format: film showing in London's cinemas. The reader would go out to see it; "
                "judge it by the film itself")

    def has_page(self, article: Article) -> bool:
        return False  # its page adds only the screenings to the credits and synopsis in the summary

    def links(self, article: Article) -> list[Link]:
        by_venue: dict[str, Link] = {}  # the next showing at each cinema
        for showing in screening.coming(article):
            by_venue.setdefault(showing.venue, Link(showing.label, showing.label, showing.url))
        return list(by_venue.values())[:SCREENINGS_SHOWN]

    def complete(self, config: Config, database: Database, articles: Sequence[Article]) -> list[Article]:
        return list(articles)
