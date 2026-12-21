"""The digest's section for articles in other languages than English."""

import threading
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass

from ..config import Config
from ..fetching.entry import Entry
from ..storage.article import Article
from ..storage.database import Database
from .section import Link, Quota

TRANSLATE_URL = "https://translate.google.com/translate"


@dataclass
class ForeignSettings:
    foreign_per_digest: int = 3
    foreign_exploration: int = 1
    max_foreign_candidates: int = 30  # foreign-language articles per day that get LLM scoring


class ForeignSection:
    """Articles from feeds in other languages, each with a link to Google's translation of its page."""
    name = "foreign"
    heading = "In other languages"
    plural = "foreign-language articles"
    activity = "read a translated foreign-language article"
    settings_type = ForeignSettings
    credits = ()

    def fetch(self, config: Config, database: Database, stop: threading.Event | None = None) -> int:
        return 0

    def skips(self, entry: Entry) -> bool:
        return False

    def quota(self, config: Config) -> Quota:
        settings = config.settings(ForeignSettings)
        return Quota(settings.max_foreign_candidates, settings.foreign_per_digest, settings.foreign_exploration)

    def wanted(self, config: Config) -> str:
        return "TRUE"

    def look_up(self, config: Config, database: Database, articles: Sequence[Article],
                stop: threading.Event | None = None) -> int:
        return 0

    def ready(self, config: Config, article: Article) -> bool:
        return True

    def prompt_line(self, article: Article) -> str:
        return ("Format: article in a foreign language; the reader would read a translation, so judge it by "
                "its topic and not its language, and write the reason in English")

    def has_page(self, article: Article) -> bool:
        return True

    def links(self, article: Article) -> list[Link]:
        query = urllib.parse.urlencode({"sl": "auto", "tl": "en", "u": article.url})
        return [Link("In English", "Read in English (Google Translate)", f"{TRANSLATE_URL}?{query}")]

    def complete(self, config: Config, database: Database, articles: Sequence[Article]) -> list[Article]:
        return list(articles)
