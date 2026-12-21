"""The digest's main section: ordinary articles."""

import threading
from collections.abc import Sequence
from dataclasses import dataclass

from ..config import Config
from ..fetching.entry import Entry
from ..storage.article import Article
from ..storage.database import Database
from .section import Link, Quota


@dataclass
class ArticleSettings:
    articles_per_digest: int = 10
    exploration: int = 2
    max_candidates: int = 150      # articles per day that get full-text + LLM scoring


class ArticleSection:
    """Articles from feeds that name no other section."""
    name = "articles"
    heading = ""
    plural = "articles"
    activity = "read an article"
    settings_type = ArticleSettings
    credits = ()

    def fetch(self, config: Config, database: Database, stop: threading.Event | None = None) -> int:
        return 0

    def skips(self, entry: Entry) -> bool:
        return False

    def quota(self, config: Config) -> Quota:
        settings = config.settings(ArticleSettings)
        return Quota(settings.max_candidates, settings.articles_per_digest, settings.exploration)

    def wanted(self, config: Config) -> str:
        return "TRUE"

    def look_up(self, config: Config, database: Database, articles: Sequence[Article],
                stop: threading.Event | None = None) -> int:
        return 0

    def ready(self, config: Config, article: Article) -> bool:
        return True

    def prompt_line(self, article: Article) -> str:
        return ""

    def has_page(self, article: Article) -> bool:
        return True

    def links(self, article: Article) -> list[Link]:
        return []

    def complete(self, config: Config, database: Database, articles: Sequence[Article]) -> list[Article]:
        return list(articles)
