"""Recognise web pages that are videos, from their address."""

import re
import urllib.parse

YOUTUBE_HOSTS = ("youtube.com", "www.youtube.com", "m.youtube.com")
VIMEO_HOSTS = ("vimeo.com", "www.vimeo.com")
# PeerTube runs on many hosts, but its video pages have distinctive paths.
PEERTUBE_PATH = re.compile(r"/videos/watch/[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}|/w/[1-9A-HJ-NP-Za-km-z]{22}")


def is_youtube_short(url: str) -> bool:
    """Whether `url` is the page of a YouTube Short."""
    try:
        parts = urllib.parse.urlsplit(url)
        return (parts.hostname or "").lower() in YOUTUBE_HOSTS and parts.path.startswith("/shorts/")
    except ValueError:
        return False


def is_video_page(url: str) -> bool:
    """Whether `url` is the page of a single video on YouTube, Vimeo or a PeerTube site."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:  # e.g. a malformed IPv6 address
        return False
    if host in YOUTUBE_HOSTS:
        return parts.path == "/watch" or parts.path.startswith(("/shorts/", "/live/"))
    if host == "youtu.be":
        return len(parts.path) > 1
    if host in VIMEO_HOSTS:
        return bool(re.match(r"/\d+(/|$)", parts.path))
    return bool(PEERTUBE_PATH.fullmatch(parts.path))
