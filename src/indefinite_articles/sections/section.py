"""What a kind of article must provide to get its own section in the digest."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from ..config import Config
from ..fetching.entry import Entry
from ..storage.article import Article
from ..storage.database import Database


@dataclass(frozen=True)
class Quota:
    """The room for one section: in the shortlist, and in the digest (of which
    `exploration` are exploratory picks)."""
    candidates: int
    per_digest: int
    exploration: int


@dataclass(frozen=True)
class Link:
    """An extra link under a digest item. The plain-text email shows `label` before the
    URL; the HTML email shows `link_text` as the link."""
    label: str
    link_text: str
    url: str


class Section(Protocol):
    """A kind of article with its own shortlist, quota and part of the digest.

    To add one, implement this in a file of its own and list it in `sections.SECTIONS`.
    """

    @property
    def heading(self) -> str:
        """Shown above the section's items in the digest; '' for no heading."""
        ...

    @property
    def plural(self) -> str:
        """What its items are called in status reports, e.g. "podcast episodes"."""
        ...

    @property
    def activity(self) -> str:
        """What the reader does with an item, e.g. "watch a video"; completes "want to ..."
        in the LLM's instructions."""
        ...

    @property
    def settings_type(self) -> type:
        """A dataclass of the section's own settings, with their defaults, read with
        `Config.settings`. Each field is a key in the config file's `[general]` table, so
        its name must not be used by anything else there."""
        ...

    @property
    def condition(self) -> str:
        """The SQL condition on `articles` that matches `holds`. It must never be NULL."""
        ...

    def skips(self, entry: Entry) -> bool:
        """Whether to leave a feed entry out altogether, whatever section it would be in."""
        ...

    def mark_entries(self, entries: Sequence[Entry], feed_data: bytes) -> None:
        """Decide which of a feed's entries are of this kind, by setting or clearing the
        fields that `holds` goes by once the entries are stored as articles.

        The parser has set `audio_url` and `video_url` to any audio or video enclosure.
        `feed_data` is the feed as downloaded. Sections asked earlier have had their turn.
        """
        ...

    def holds(self, article: Article) -> bool:
        """Whether the article is of this kind. If several sections hold an article, it
        belongs to the one `Sections` asks first."""
        ...

    def quota(self, config: Config) -> Quota:
        """The section's room in the shortlist and the digest."""
        ...

    def prompt_line(self, article: Article) -> str:
        """A line telling the LLM what it is scoring, or '' if there is nothing to add."""
        ...

    def has_page(self, article: Article) -> bool:
        """Whether the article's URL is a web page whose text is worth downloading."""
        ...

    def links(self, article: Article) -> list[Link]:
        """Links to show in the digest besides the article's URL."""
        ...

    def complete(self, config: Config, database: Database, articles: Sequence[Article]) -> list[Article]:
        """The section's picks, in the same order, with any details looked up just before
        the digest is sent. The digest waits for this, so it must be quick and must not
        raise for network trouble."""
        ...
