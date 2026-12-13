"""A show on Apple Podcasts, and finding a feed's episodes among its own."""

import re
import urllib.parse
from collections.abc import Iterable
from dataclasses import dataclass

from ..storage.article import Article, title_key

# A leading episode number: "538: ", "#12 - ", "Ep. 7 | ", "Episode 41. ".
EPISODE_NUMBER = re.compile(r"^\s*(?:(?:episode|ep)\.?\s*)?#?\d+\s*[:.|\-\u2013\u2014]\s*", re.IGNORECASE)


def episode_title_key(title: str) -> str:
    """The title's `title_key` without a leading episode number."""
    return title_key(EPISODE_NUMBER.sub("", title, count=1))


def audio_key_of(url: str) -> str:
    """An audio URL's last two path segments, lowercased, ignoring its host, other path and query;
    with the host when the path is shorter, since a lone file name like `1.mp3` says little."""
    parts = urllib.parse.urlsplit(url.strip().lower())
    segments = [segment for segment in parts.path.split("/") if segment]
    if not segments:
        return ""
    if len(segments) < 2:
        segments.insert(0, parts.netloc.removeprefix("www."))
    return "/".join(segments[-2:])


@dataclass(frozen=True)
class AppleEpisode:
    title_key: str      # `episode_title_key` of the title
    audio_key: str      # `audio_key_of` of the audio URL
    link: str


@dataclass
class AppleShow:
    """A show on Apple Podcasts and its newest episodes."""
    collection_id: str
    episodes: list[AppleEpisode]

    def link_for(self, article: Article) -> str:
        """The Apple Podcasts link of the article's episode, or '' if Apple doesn't list it."""
        key = episode_title_key(article.title)
        audio = audio_key_of(article.audio_url or "")
        for episode in self.episodes:
            if (audio and episode.audio_key == audio) or (key and episode.title_key == key):
                return episode.link
        return ""

    def shares_episodes_with(self, articles: Iterable[Article]) -> bool:
        return any(self.link_for(article) for article in articles)
