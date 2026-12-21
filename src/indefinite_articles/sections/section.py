"""What a kind of article must provide to get its own section in the digest."""

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from ..config import Config
from ..fetching.entry import Entry
from ..storage.article import Article
from ..storage.database import Database

# Shared by the sections of things to go to, so that the digest lists them as one.
WHATS_ON_HEADING = "What's on in London"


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
    image_url: str = ""  # shown before the link text, in the HTML email only


class Section(Protocol):
    """A kind of article with its own shortlist, quota and part of the digest.

    To add one, implement this in a file of its own and list it in `sections.SECTIONS`.
    """

    @property
    def name(self) -> str:
        """What the feeds file calls it (`section="podcasts"`); also stored in `articles.section`.
        Lower-case letters only."""
        ...

    @property
    def heading(self) -> str:
        """Shown above the section's items in the digest; '' for no heading. Sections that follow
        each other and have the same heading are shown as one."""
        ...

    @property
    def credits(self) -> tuple[Link, ...]:
        """Who the section's items come from, if that must be shown, below them."""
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

    def fetch(self, config: Config, database: Database, stop: threading.Event | None = None) -> int:
        """Store new items that come from elsewhere than the feeds; returns how many. Called at
        each feed fetch, so it must check for itself whether the section has room in the digest.
        Must not raise for network trouble."""
        ...

    def skips(self, entry: Entry) -> bool:
        """Whether to leave a feed entry out altogether, whatever section it would be in."""
        ...

    def quota(self, config: Config) -> Quota:
        """The section's room in the shortlist and the digest."""
        ...

    def wanted(self, config: Config) -> str:
        """An SQL condition on `articles` that the section's stored articles must meet to be
        shortlisted or sent; "TRUE" for no condition. It should accept details still unknown."""
        ...

    def look_up(self, config: Config, database: Database, articles: Sequence[Article],
                stop: threading.Event | None = None) -> int:
        """Store details that `wanted` needs and the feed didn't give, for the section's
        candidates `articles`, before they are scored; returns how many articles got any.
        Must not raise for network trouble."""
        ...

    def ready(self, config: Config, article: Article) -> bool:
        """Whether a candidate may be LLM-scored: False while `look_up` hasn't found details
        that `wanted` needs (it is tried again next round), so the LLM isn't spent on an
        article that may turn out to be unwanted."""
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
