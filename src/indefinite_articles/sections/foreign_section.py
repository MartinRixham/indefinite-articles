"""The digest's section for articles in other languages than English."""

import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass

from ..config import Config
from ..fetching.entry import Entry
from ..storage.article import Article
from ..storage.database import Database
from .foreign_text import is_foreign
from .section import Link, Quota

TRANSLATE_URL = "https://translate.google.com/translate"


@dataclass
class ForeignSettings:
    foreign_per_digest: int = 3
    foreign_exploration: int = 1
    max_foreign_candidates: int = 30  # foreign-language articles per day that get LLM scoring


class ForeignSection:
    """Articles marked `foreign_language`, each with a link to Google's translation of its page.

    It must come after the podcast and video sections, as it only takes what they leave:
    translating the page of an episode or a video doesn't help to follow it.
    """
    heading = "In other languages"
    plural = "foreign-language articles"
    activity = "read a translated foreign-language article"
    settings_type = ForeignSettings
    condition = "foreign_language"

    def skips(self, entry: Entry) -> bool:
        return False

    def mark_entries(self, entries: Sequence[Entry], feed_data: bytes) -> None:
        """Set `foreign_language` on the articles that aren't in English.

        This goes by the text, as the language a feed declares is often its software's
        default. An entry with too little text to tell is taken to be in its feed's language.
        """
        texts = [f"{entry.title}. {entry.summary}" for entry in entries]
        verdicts = [is_foreign(text) for text in texts]
        if None in verdicts:
            # Judged by the entries that could be told, else by all the text together.
            known = [verdict for verdict in verdicts if verdict is not None]
            feed_is_foreign = 2 * sum(known) > len(known) if known else bool(is_foreign(" ".join(texts)))
            verdicts = [feed_is_foreign if verdict is None else verdict for verdict in verdicts]
        for entry, verdict in zip(entries, verdicts):
            entry.foreign_language = bool(verdict) and not entry.audio_url and not entry.video_url

    def holds(self, article: Article) -> bool:
        return bool(article.foreign_language)

    def quota(self, config: Config) -> Quota:
        settings = config.settings(ForeignSettings)
        return Quota(settings.max_foreign_candidates, settings.foreign_per_digest, settings.foreign_exploration)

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
