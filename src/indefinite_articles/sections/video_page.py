"""Recognise YouTube Shorts from their address."""

import urllib.parse

YOUTUBE_HOSTS = ("youtube.com", "www.youtube.com", "m.youtube.com")


def is_youtube_short(url: str) -> bool:
    """Whether `url` is the page of a YouTube Short."""
    try:
        parts = urllib.parse.urlsplit(url)
        return (parts.hostname or "").lower() in YOUTUBE_HOSTS and parts.path.startswith("/shorts/")
    except ValueError:
        return False
