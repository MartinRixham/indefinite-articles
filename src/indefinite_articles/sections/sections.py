"""The digest's sections, and which one each article belongs to."""

from collections.abc import Callable, Iterable, Iterator

from ..config import Config
from ..fetching.entry import Entry
from ..storage.article import Article
from ..storage.database import Database
from .section import Quota, Section


class Sections:
    """Sections in digest order: `main` first, then the `others`.

    An article belongs to the first of the `others` that holds it, or else to `main`.
    """

    def __init__(self, main: Section, *others: Section):
        self.main = main
        self.others = others

    def __iter__(self) -> Iterator[Section]:
        return iter((self.main, *self.others))

    def sort_entries(self, entries: Iterable[Entry], feed_data: bytes) -> list[Entry]:
        """The entries of a newly parsed feed that are worth storing, each marked as what it is."""
        kept = [entry for entry in entries if not any(section.skips(entry) for section in self)]
        for section in (*self.others, self.main):
            section.mark_entries(kept, feed_data)
        return kept

    def section_of(self, article: Article) -> Section:
        return next((section for section in self.others if section.holds(article)), self.main)

    def condition(self, section: Section) -> str:
        """The SQL condition on `articles` for belonging to `section` (see `section_of`)."""
        earlier = self.others if section is self.main else self.others[:self.others.index(section)]
        return " AND ".join([f"({section.condition})", *(f"NOT ({other.condition})" for other in earlier)])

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
