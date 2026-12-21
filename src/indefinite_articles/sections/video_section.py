"""The digest's section for videos."""

import threading
from collections.abc import Sequence
from dataclasses import dataclass

from ..config import Config
from ..fetching import youtube
from ..fetching.entry import Entry
from ..storage.article import Article
from ..storage.database import Database
from .section import Link, Quota
from .video_page import is_youtube_short, is_youtube_video


@dataclass
class VideoSettings:
    videos_per_digest: int = 3
    video_exploration: int = 1
    max_video_candidates: int = 30  # videos per day that get LLM scoring
    min_video_minutes: int = 10     # leave out shorter videos; 0 for no minimum
    live_videos: bool = False       # whether to include live streams and recordings of them


class VideoSection:
    """Videos: a `video_url` is the file, for feeds that enclose one. Otherwise the URL is a video site's page."""
    name = "videos"
    heading = "Videos"
    plural = "videos"
    activity = "watch a video"
    settings_type = VideoSettings
    credits = ()

    def fetch(self, config: Config, database: Database, stop: threading.Event | None = None) -> int:
        return 0

    def skips(self, entry: Entry) -> bool:
        return is_youtube_short(entry.url)

    def quota(self, config: Config) -> Quota:
        settings = config.settings(VideoSettings)
        return Quota(settings.max_video_candidates, settings.videos_per_digest, settings.video_exploration)

    def wanted(self, config: Config) -> str:
        settings = config.settings(VideoSettings)
        conditions = [f"(duration IS NULL OR duration >= {settings.min_video_minutes * 60})"]
        if not settings.live_videos:
            conditions.append("COALESCE(live_stream, 0) = 0")
        return " AND ".join(conditions)

    def look_up(self, config: Config, database: Database, articles: Sequence[Article],
                stop: threading.Event | None = None) -> int:
        return youtube.add_details(database, [article for article in articles if _needs_details(config, article)],
                                   stop)

    def ready(self, config: Config, article: Article) -> bool:
        # Until its page has been read (the read may have failed), a video might be a live stream or too short.
        return article.live_stream is not None or not _needs_details(config, article)

    def prompt_line(self, article: Article) -> str:
        length = f", {article.length_label}" if article.length_label else ""
        return f"Format: video{length}; the reader would watch it, judge it by its topic and maker"

    def has_page(self, article: Article) -> bool:
        # A video site's page has no article text.
        return bool(article.video_url) and article.url != article.video_url

    def links(self, article: Article) -> list[Link]:
        if article.video_url and article.video_url != article.url:
            return [Link("Video file", "Watch (video file)", article.video_url)]
        return []

    def complete(self, config: Config, database: Database, articles: Sequence[Article]) -> list[Article]:
        return list(articles)


def _needs_details(config: Config, article: Article) -> bool:
    """Whether `wanted` needs the details of `article` that only its YouTube page has."""
    settings = config.settings(VideoSettings)
    if settings.min_video_minutes <= 0 and settings.live_videos:
        return False  # every video is wanted
    return is_youtube_video(article.url)
