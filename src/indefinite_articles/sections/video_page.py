"""Recognise YouTube videos and Shorts from their address."""

import urllib.parse

YOUTUBE_HOSTS = ("youtube.com", "www.youtube.com", "m.youtube.com")


def _youtube_path(url: str) -> str:
    """The path of a YouTube page, or '' if `url` isn't one."""
    try:
        parts = urllib.parse.urlsplit(url)
        on_youtube = parts.scheme in ("http", "https") and (parts.hostname or "").lower() in YOUTUBE_HOSTS
        return parts.path if on_youtube else ""
    except ValueError:
        return ""


def is_youtube_short(url: str) -> bool:
    """Whether `url` is the page of a YouTube Short."""
    return _youtube_path(url).startswith("/shorts/")


def is_youtube_video(url: str) -> bool:
    """Whether `url` is the page of an ordinary YouTube video or a live stream."""
    return _youtube_path(url) == "/watch"
