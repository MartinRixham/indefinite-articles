"""The digest's section for research papers."""

import dataclasses
import threading
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass

from ..config import Config
from ..fetching import open_access
from ..fetching.entry import Entry
from ..storage.article import Article
from ..storage.database import Database
from .journal_news import is_journal_news
from .section import Link, Quota

SCHOLAR_URL = "https://scholar.google.com/scholar"


@dataclass
class JournalSettings:
    journals_per_digest: int = 3
    journal_exploration: int = 1
    max_journal_candidates: int = 30  # papers per day that get LLM scoring
    open_access_links: bool = True    # look up free copies of the digest's papers in OpenAlex


class JournalSection:
    """Papers from academic journals and preprint servers.

    The picks get a link to a free copy, if their authors or publisher made one public, as the
    digest is sent. A paper without one gets a Google Scholar search, which finds copies that
    appear later.
    """
    name = "journals"
    heading = "Research papers"
    plural = "research papers"
    activity = "read a research paper"
    settings_type = JournalSettings
    credits = ()

    def fetch(self, config: Config, database: Database, stop: threading.Event | None = None) -> int:
        return 0

    def skips(self, entry: Entry) -> bool:
        return is_journal_news(entry)

    def quota(self, config: Config) -> Quota:
        settings = config.settings(JournalSettings)
        return Quota(settings.max_journal_candidates, settings.journals_per_digest, settings.journal_exploration)

    def wanted(self, config: Config) -> str:
        return "TRUE"

    def look_up(self, config: Config, database: Database, articles: Sequence[Article],
                stop: threading.Event | None = None) -> int:
        return 0

    def ready(self, config: Config, article: Article) -> bool:
        return True

    def prompt_line(self, article: Article) -> str:
        return ("Format: item from an academic journal or preprint server, often only its abstract; "
                "judge it by its topic and findings")

    def has_page(self, article: Article) -> bool:
        return True

    def links(self, article: Article) -> list[Link]:
        if article.open_access_url:
            return [Link("Free copy", "Free copy", article.open_access_url)]
        if article.doi:  # preprint servers' feeds have none: their papers are free already
            query = urllib.parse.urlencode({"q": article.title})
            return [Link("Find a copy", "Find a copy (Google Scholar)", f"{SCHOLAR_URL}?{query}")]
        return []

    def complete(self, config: Config, database: Database, articles: Sequence[Article]) -> list[Article]:
        if not config.settings(JournalSettings).open_access_links:
            return list(articles)
        found = open_access.add_links(database, articles)
        return [dataclasses.replace(article, open_access_url=found[article.id]) if article.id in found else article
                for article in articles]
