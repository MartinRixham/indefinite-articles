"""The digest's section for podcast episodes."""

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

from ..config import Config
from ..fetching import apple_podcasts
from ..fetching.entry import Entry
from ..storage.article import Article
from ..storage.database import Database
from .media_feed import publishes_episodes
from .section import Link, Quota


@dataclass
class PodcastSettings:
    podcasts_per_digest: int = 3
    podcast_exploration: int = 1
    max_podcast_candidates: int = 30  # podcast episodes per day that get LLM scoring
    apple_podcasts_links: bool = True  # look up the digest's episodes on Apple Podcasts


class PodcastSection:
    """Articles with an `audio_url`. The picks get Apple Podcasts links as the digest is sent."""
    heading = "Podcast episodes"
    plural = "podcast episodes"
    activity = "listen to a podcast episode"
    settings_type = PodcastSettings
    condition = "audio_url IS NOT NULL"

    def skips(self, entry: Entry) -> bool:
        return False

    def mark_entries(self, entries: Sequence[Entry], feed_data: bytes) -> None:
        """Clear `audio_url` on entries with audio that aren't podcast episodes.

        Many article feeds attach audio to some or most posts: a read-aloud version of the article
        (often machine-generated), or a clip it embeds. Podcast episodes are told apart by an
        `itunes:duration`, or by coming from a feed that declares a podcast namespace and in which
        most entries have audio (some podcast hosts leave the duration out).
        """
        episode_feed = publishes_episodes(feed_data, [entry.audio_url for entry in entries])
        for entry in entries:
            if entry.audio_url and entry.duration is None and not episode_feed:
                entry.audio_url = ""

    def holds(self, article: Article) -> bool:
        return bool(article.audio_url)

    def quota(self, config: Config) -> Quota:
        settings = config.settings(PodcastSettings)
        return Quota(settings.max_podcast_candidates, settings.podcasts_per_digest, settings.podcast_exploration)

    def prompt_line(self, article: Article) -> str:
        length = f", {article.length_label}" if article.length_label else ""
        return f"Format: podcast episode{length}; the reader would listen to it, judge it by its topic and guests"

    def has_page(self, article: Article) -> bool:
        return article.url != article.audio_url

    def links(self, article: Article) -> list[Link]:
        links = []
        if article.audio_url and article.audio_url != article.url:
            links.append(Link("Listen", "Listen (audio file)", article.audio_url))
        if article.apple_url:
            links.append(Link("Apple Podcasts", "Apple Podcasts", article.apple_url))
        return links

    def complete(self, config: Config, database: Database, articles: Sequence[Article]) -> list[Article]:
        if not config.settings(PodcastSettings).apple_podcasts_links:
            return list(articles)
        found = apple_podcasts.add_links(database, articles)
        return [dataclasses.replace(article, apple_url=found[article.id]) if article.id in found else article
                for article in articles]
