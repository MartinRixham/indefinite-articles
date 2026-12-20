"""The digest's section for films showing in London."""

import threading
from collections.abc import Sequence
from dataclasses import dataclass

from ..config import Config
from ..fetching import cinema_listings
from ..fetching.entry import Entry
from ..storage.article import Article
from ..storage.database import Database
from .section import Link, Quota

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
    the credit in the heading.
    """
    name = "films"
    heading = "Films showing in London (screening data from Clusterflick, clusterflick.com, CC BY 4.0)"
    plural = "films"
    activity = "see a film at the cinema"
    settings_type = FilmSettings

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
        seconds = config.settings(FilmSettings).film_days * 86400
        return ("EXISTS (SELECT 1 FROM json_each(articles.screenings) AS screening WHERE "
                f"screening.value ->> 'time' BETWEEN unixepoch() AND unixepoch() + {seconds})")

    def look_up(self, config: Config, database: Database, articles: Sequence[Article],
                stop: threading.Event | None = None) -> int:
        return 0

    def prompt_line(self, article: Article) -> str:
        # The film's page, which has the synopsis, doesn't name the director.
        return (f"Format: film showing in London's cinemas. {article.summary} The reader would go out to see it; "
                "judge it by the film itself")

    def has_page(self, article: Article) -> bool:
        return True

    def links(self, article: Article) -> list[Link]:
        return [Link(screening.label, screening.label, screening.url)
                for screening in cinema_listings.next_screenings(article, SCREENINGS_SHOWN)]

    def complete(self, config: Config, database: Database, articles: Sequence[Article]) -> list[Article]:
        return list(articles)
