"""The digest's sections, and which one each article belongs to."""

import threading
from collections.abc import Callable, Iterable, Iterator

from ..config import Config
from ..fetching.entry import Entry
from ..storage.article import Article
from ..storage.database import Database
from .section import Quota, Section


class Sections:
    """Sections in digest order: `main` first, then the `others`.

    An article belongs to the section its feed names in the feeds file, or else to `main`.
    """

    def __init__(self, main: Section, *others: Section):
        self.main = main
        self.others = others

    def __iter__(self) -> Iterator[Section]:
        return iter((self.main, *self.others))

    @property
    def names(self) -> list[str]:
        return [section.name for section in self]

    def skips(self, entry: Entry) -> bool:
        """Whether any section says to leave this feed entry out."""
        return any(section.skips(entry) for section in self)

    def section_of(self, article: Article) -> Section:
        return next((section for section in self.others if section.name == article.section), self.main)

    def condition(self, section: Section) -> str:
        """The SQL condition on `articles` for belonging to `section` (see `section_of`)."""
        if section is self.main:
            return " AND ".join(["TRUE", *(f"section != '{other.name}'" for other in self.others)])
        return f"section = '{section.name}'"

    def wanted(self, config: Config) -> str:
        """The SQL condition on `articles` for being wanted by the section they belong to."""
        return " AND ".join(f"(NOT ({self.condition(section)}) OR ({section.wanted(config)}))" for section in self)

    def fetch(self, config: Config, database: Database, stop: threading.Event | None = None) -> int:
        """Have each section store what it gets from elsewhere than the feeds; returns how many items were new."""
        return sum(section.fetch(config, database, stop) for section in self)

    def look_up(self, config: Config, database: Database, articles: Iterable[Article],
                stop: threading.Event | None = None) -> int:
        """Have each section look up missing details of its share of `articles`; returns how many got any."""
        return sum(section.look_up(config, database, group, stop) for section, group in self.split_articles(articles))

    def ready(self, config: Config, article: Article) -> bool:
        """Whether the section `article` belongs to lets it be scored yet."""
        return self.section_of(article).ready(config, article)

    def split[Item](self, items: Iterable[Item], article_of: Callable[[Item], Article],
                    ) -> list[tuple[Section, list[Item]]]:
        """Every section, in digest order, with its items in their original order."""
        groups: dict[Section, list[Item]] = {section: [] for section in self}
        for item in items:
            groups[self.section_of(article_of(item))].append(item)
        return list(groups.items())

    def split_articles(self, articles: Iterable[Article]) -> list[tuple[Section, list[Article]]]:
        return self.split(articles, lambda article: article)

    def with_room(self, config: Config, articles: Iterable[Article]) -> list[tuple[Section, Quota, list[Article]]]:
        """The sections the digest has room for, each with its quota and its share of `articles`."""
        return [(section, quota, group) for section, group in self.split_articles(articles)
                if (quota := section.quota(config)).per_digest > 0]

    def counts(self, database: Database) -> dict[str, int]:
        """How many stored articles belong to each section but the main one, by its `plural`."""
        return {section.plural: database.count_articles(self.condition(section)) for section in self.others}
