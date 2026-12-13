"""The digest's main section: ordinary articles."""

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
    """Holds every article, so it must be the last section asked (see `Sections`)."""
    heading = ""
    plural = "articles"
    activity = "read an article"
    settings_type = ArticleSettings
    condition = "TRUE"

    def skips(self, entry: Entry) -> bool:
        return False

    def mark_entries(self, entries: Sequence[Entry], feed_data: bytes) -> None:
        pass  # whatever the other sections don't claim is an article

    def holds(self, article: Article) -> bool:
        return True

    def quota(self, config: Config) -> Quota:
        settings = config.settings(ArticleSettings)
        return Quota(settings.max_candidates, settings.articles_per_digest, settings.exploration)

    def prompt_line(self, article: Article) -> str:
        return ""

    def has_page(self, article: Article) -> bool:
        return True

    def links(self, article: Article) -> list[Link]:
        return []

    def complete(self, config: Config, database: Database, articles: Sequence[Article]) -> list[Article]:
        return list(articles)
