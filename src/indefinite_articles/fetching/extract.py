"""Fetch article pages and extract their main text, so the LLM judges more than a headline."""

import ipaddress
import logging
import re
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from http.client import HTTPMessage
from typing import IO

from ..config import Config
from ..storage.article import Article
from ..storage.database import Database
from .feeds import USER_AGENT
from .page_extractor import PageExtractor

log = logging.getLogger(__name__)

MAX_PAGE_BYTES = 3 * 1024 * 1024
TIMEOUT = 20
MIN_GOOD_CHARACTERS = 300


class BlockedAddress(Exception):
    pass


def _extract_text(html: str, max_characters: int = 2000) -> str:
    parser = PageExtractor()
    try:
        parser.feed(html)
        parser.close()
    except Exception as error:  # malformed markup: use whatever was collected
        log.debug("html parse error: %s", error)
    text = _main_text([block for block in parser.blocks if not block[2]])
    if len(text) < MIN_GOOD_CHARACTERS:
        # Filtering removed most of the page: it was probably wrapped in a "footer" etc.
        everything = _main_text(parser.blocks)
        if len(everything) >= 2 * len(text):
            text = everything
    if len(text) < 200 and parser.metadata.get("description"):
        text = (parser.metadata["description"] + "\n" + text).strip()
    if len(text) > max_characters:
        text = text[: max_characters - 1].rsplit(" ", 1)[0] + "…"
    return text


def _main_text(blocks: Sequence[tuple[str, int, bool]]) -> str:
    """Prefer <article>, then <main>; keep reasonably long blocks (real paragraphs)."""
    best = max((level for _, level, _ in blocks), default=0)
    return "\n".join(text for text, level, _ in blocks if level == best and (
        len(text) >= 60 or text.endswith((".", "?", "!", ":"))))


def _check_host(host: str, allow_private: bool):
    if allow_private:
        return
    try:
        address_infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as error:
        raise urllib.error.URLError(error) from None
    for info in address_infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise BlockedAddress(f"{host} resolves to non-public address {ip}")


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, allow_private: bool):
        self.allow_private = allow_private

    def redirect_request(self, req: urllib.request.Request, fp: IO[bytes], code: int, msg: str,
                         headers: HTTPMessage, newurl: str) -> urllib.request.Request | None:
        parts = urllib.parse.urlsplit(newurl)
        if parts.scheme not in ("http", "https"):
            raise BlockedAddress(f"redirect to {parts.scheme} URL")
        _check_host(parts.hostname or "", self.allow_private)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_page(url: str, max_characters: int, allow_private: bool = False) -> str:
    """Download `url` and return its extracted main text ('' if none)."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise BlockedAddress(f"unsupported URL {url!r}")
    # Feed content is third-party: don't let it point us at services on the LAN or localhost.
    _check_host(parts.hostname, allow_private)
    opener = urllib.request.build_opener(_SafeRedirect(allow_private))
    request = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
        "Accept-Language": "en;q=1.0, *;q=0.5",
    })
    with opener.open(request, timeout=TIMEOUT) as response:
        content_type = response.headers.get_content_type()
        if content_type not in ("text/html", "application/xhtml+xml"):
            raise ValueError(f"not HTML ({content_type})")
        raw = response.read(MAX_PAGE_BYTES)
        charset = response.headers.get_content_charset()
    if not charset:
        match = re.search(rb'<meta[^>]+charset=["\']?([\w-]+)', raw[:4096], re.I)
        charset = match.group(1).decode() if match else "utf-8"
    try:
        html = raw.decode(charset, errors="replace")
    except LookupError:
        html = raw.decode("utf-8", errors="replace")
    return _extract_text(html, max_characters)


@dataclass
class ArticleContent:
    """The page text fetched for one article, and its content status."""
    article_id: int
    text: str | None
    status: str

    def store(self, database: Database) -> None:
        """Save the text and status, and commit, so the write lock isn't held while waiting for more pages."""
        database.set_content(self)
        database.connection.commit()
        if self.status != "ok":
            log.debug("article %d: %s", self.article_id, self.status)


def _fetch_article(config: Config, stop: threading.Event | None, article: Article) -> ArticleContent:
    if stop is not None and stop.is_set():
        return ArticleContent(article.id, None, "skipped")
    if article.url in (article.audio_url, article.video_url):
        # A podcast episode or video file with no web page of its own, or a video site's page,
        # which has no article text: the feed's description is all there is.
        return ArticleContent(article.id, "", "empty")
    try:
        text = fetch_page(article.url, config.article_chars, config.allow_private_addresses)
        return ArticleContent(article.id, text, "ok" if text else "empty")
    except BlockedAddress as error:
        return ArticleContent(article.id, "", f"blocked: {error}")
    except Exception as error:
        return ArticleContent(article.id, "", f"failed: {str(error)[:150]}")


def enrich_candidates(config: Config, database: Database, stop: threading.Event | None = None) -> int:
    """Fetch page text for candidate articles that haven't been tried yet."""
    if not config.fetch_full_articles:
        return 0
    from ..ranking.ranker import shortlist
    todo = [article for article in shortlist(config, database) if article.awaiting_full_text]
    if not todo:
        return 0
    ok = 0
    with ThreadPoolExecutor(max_workers=max(1, config.fetch_workers)) as pool:
        for content in pool.map(partial(_fetch_article, config, stop), todo):
            if content.status == "skipped":
                continue
            content.store(database)
            ok += content.status == "ok"
    database.connection.commit()
    log.info("fetched full text for %d/%d articles", ok, len(todo))
    return ok
