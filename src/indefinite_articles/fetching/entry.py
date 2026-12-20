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
    doi: str = ""                # of a paper in a journal's feed, e.g. "10.1038/s41586-021-03819-2"
    kinds: tuple[str, ...] = ()  # what a journal's feed calls it, e.g. "Research Article" or "Editorial"
    identity: str = ""           # what to recognise duplicates by, if not the title

    @property
    def title_key(self) -> str:
        return title_key(self.identity or self.title)
