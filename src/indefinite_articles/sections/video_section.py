"""The digest's section for videos."""

from collections.abc import Sequence
from dataclasses import dataclass

from ..config import Config
from ..fetching.entry import Entry
from ..storage.article import Article
from ..storage.database import Database
from .media_feed import publishes_episodes
from .section import Link, Quota
from .video_page import is_video_page, is_youtube_short


@dataclass
class VideoSettings:
    videos_per_digest: int = 3
    video_exploration: int = 1
    max_video_candidates: int = 30  # videos per day that get LLM scoring


class VideoSection:
    """Articles with a `video_url`: the video's page, or its file."""
    heading = "Videos"
    plural = "videos"
    activity = "watch a video"
    settings_type = VideoSettings
    condition = "video_url IS NOT NULL"

    def skips(self, entry: Entry) -> bool:
        return is_youtube_short(entry.url)

    def mark_entries(self, entries: Sequence[Entry], feed_data: bytes) -> None:
        """Set `video_url` on the entries that are videos, and clear it on the others.

        An entry is a video if its link is a video's page (so a link blog's entry can be one too),
        or if it has a video enclosure and passes the test for podcast episodes: article feeds
        also attach clips. An entry with both audio and video stays a podcast episode.
        """
        episode_feed = publishes_episodes(feed_data, [entry.video_url for entry in entries])
        for entry in entries:
            if entry.audio_url:
                entry.video_url = ""
            elif is_video_page(entry.url):
                entry.video_url = entry.url
            elif entry.duration is None and not episode_feed:
                entry.video_url = ""

    def holds(self, article: Article) -> bool:
        return bool(article.video_url)

    def quota(self, config: Config) -> Quota:
        settings = config.settings(VideoSettings)
        return Quota(settings.max_video_candidates, settings.videos_per_digest, settings.video_exploration)

    def prompt_line(self, article: Article) -> str:
        length = f", {article.length_label}" if article.length_label else ""
        return f"Format: video{length}; the reader would watch it, judge it by its topic and maker"

    def has_page(self, article: Article) -> bool:
        return article.url != article.video_url  # a video site's page has no article text

    def links(self, article: Article) -> list[Link]:
        if article.video_url and article.video_url != article.url:
            return [Link("Video file", "Watch (video file)", article.video_url)]
        return []

    def complete(self, config: Config, database: Database, articles: Sequence[Article]) -> list[Article]:
        return list(articles)
