"""The digest's section for videos."""

from collections.abc import Sequence
from dataclasses import dataclass

from ..config import Config
from ..fetching.entry import Entry
from ..storage.article import Article
from ..storage.database import Database
from .section import Link, Quota
from .video_page import is_youtube_short


@dataclass
class VideoSettings:
    videos_per_digest: int = 3
    video_exploration: int = 1
    max_video_candidates: int = 30  # videos per day that get LLM scoring


class VideoSection:
    """Videos: a `video_url` is the file, for feeds that enclose one. Otherwise the URL is a video site's page."""
    name = "videos"
    heading = "Videos"
    plural = "videos"
    activity = "watch a video"
    settings_type = VideoSettings

    def skips(self, entry: Entry) -> bool:
        return is_youtube_short(entry.url)

    def quota(self, config: Config) -> Quota:
        settings = config.settings(VideoSettings)
        return Quota(settings.max_video_candidates, settings.videos_per_digest, settings.video_exploration)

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
