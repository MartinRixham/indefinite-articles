"""An entry read from a feed, before it is stored as an article."""

from dataclasses import dataclass

from ..storage.article import title_key


@dataclass
class Entry:
    url: str
    title: str
    summary: str
    published: float | None
    audio_url: str = ""          # the audio enclosure, if any
    duration: float | None = None  # of the audio or video in seconds, when the feed gives it
    video_url: str = ""          # the video enclosure, if any

    @property
    def title_key(self) -> str:
        return title_key(self.title)
