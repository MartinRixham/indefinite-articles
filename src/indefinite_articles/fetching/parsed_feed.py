"""Parse RSS 2.0 / RSS 1.0 (RDF) / Atom feeds using only the standard library."""

import email.utils
import html
import html.entities
import re
import urllib.parse
import xml.etree.ElementTree as ElementTree
from datetime import datetime

from ..sections import SECTIONS
from .entry import Entry
from .text_extractor import TextExtractor

SUMMARY_CHARACTERS = 2000  # enough for the embedding pre-filter to see more than the opening lines

_XML_ENTITIES = {"amp", "lt", "gt", "quot", "apos"}
# The media an enclosure can hold, as the first part of its MIME type, and the file extensions of each.
MEDIA_EXTENSIONS = {
    "audio": (".mp3", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".wav", ".flac"),
    "video": (".mp4", ".m4v", ".mov", ".webm", ".mkv", ".ogv"),
}


class ParsedFeed:
    """A feed's title and its entries."""

    def __init__(self, title: str, entries: list[Entry]):
        self.title = title
        self.entries = entries

    def __repr__(self) -> str:
        return f"ParsedFeed({self.title!r}, {len(self.entries)} entries)"

    @classmethod
    def parse(cls, data: bytes) -> "ParsedFeed":
        """Parse a feed body. Tolerates common breakage in real-world feeds.

        Entries that a section of the digest skips are left out.
        """
        parsed = cls._parse_any(data)
        parsed.entries = [entry for entry in parsed.entries if not SECTIONS.skips(entry)]
        return parsed

    @classmethod
    def _parse_any(cls, data: bytes) -> "ParsedFeed":
        data = data.lstrip(b"\xef\xbb\xbf \t\r\n")
        head = data[:200].lower()
        if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
            raise ValueError("got an HTML page, not a feed")
        try:
            root = ElementTree.fromstring(data)
        except ElementTree.ParseError as first:
            text = data.decode("utf-8", errors="replace")
            text = re.sub(r"^.*?(?=<\?xml)", "", text, count=1, flags=re.S)  # junk before declaration
            text = re.sub(r"^<\?xml[^>]*\?>", "", text)  # (encoding is now utf-8 text)
            try:
                root = ElementTree.fromstring(_fix_entities(text))
            except ElementTree.ParseError:
                parsed = cls._parse_leniently(text)
                if not parsed.entries:
                    raise first
                return parsed
        if _local(root.tag) == "feed":
            return cls._parse_atom(root)
        return cls._parse_rss(root)

    @classmethod
    def _parse_atom(cls, root: ElementTree.Element) -> "ParsedFeed":
        entries: list[Entry] = []
        for entry in root:
            if _local(entry.tag) != "entry":
                continue
            url = audio_url = video_url = ""
            for link in entry:
                if _local(link.tag) != "link":
                    continue
                relation = link.get("rel", "alternate")
                if relation == "alternate" and not url:
                    url = link.get("href", "")
                elif relation == "enclosure":
                    address = link.get("href", "").strip()
                    if not audio_url and _is_media("audio", link.get("type"), address):
                        audio_url = address
                    elif not video_url and _is_media("video", link.get("type"), address):
                        video_url = address
            url = url or audio_url or video_url
            title = TextExtractor.extract(_text(entry, "title"))
            date = _text(entry, "published") or _text(entry, "updated")
            if url and title:
                media_group = _child(entry, "group")  # YouTube puts a video's description in here
                media_description = _text(media_group, "description") if media_group is not None else ""
                summary = _summarise(_text(entry, "summary"), _text(entry, "content"), media_description)
                entries.append(Entry(url, title, summary, _parse_date(date), audio_url,
                                     _parse_duration(_text(entry, "duration")) if audio_url or video_url else None,
                                     video_url, _parse_doi(url, _text(entry, "doi"), _text(entry, "identifier")),
                                     _kinds(_text(entry, "type"), _text(entry, "section"))))
        return cls(TextExtractor.extract(_text(root, "title")), entries)

    @classmethod
    def _parse_rss(cls, root: ElementTree.Element) -> "ParsedFeed":
        """RSS 2.0 (<rss><channel><item>) or RSS 1.0 (<rdf:RDF><item>)."""
        channel = _child(root, "channel")
        feed_title = _text(channel, "title") if channel is not None else ""
        entries: list[Entry] = []
        for item in root.iter():
            if _local(item.tag) != "item":
                continue
            url = _text(item, "link")
            if not url:
                guid = _child(item, "guid")
                if guid is not None and guid.get("isPermaLink", "true") != "false":
                    url = (guid.text or "").strip()
                    if not url.startswith(("http://", "https://")):
                        url = ""  # podcast feeds often use an opaque id without isPermaLink="false"
            audio_url = _rss_media_url("audio", item)
            video_url = _rss_media_url("video", item)
            url = url or audio_url or video_url
            title = TextExtractor.extract(_text(item, "title"))
            date = _text(item, "pubDate", "date", "published", "updated")
            if url and title:
                summary = _summarise(_text(item, "description"), _text(item, "encoded"), _text(item, "summary"))
                entries.append(Entry(url, title, summary, _parse_date(date), audio_url,
                                     _parse_duration(_text(item, "duration")) if audio_url or video_url else None,
                                     video_url, _parse_doi(url, _text(item, "doi"), _text(item, "identifier")),
                                     _kinds(_text(item, "type"), _text(item, "section"))))
        return cls(TextExtractor.extract(feed_title), entries)

    @classmethod
    def _parse_leniently(cls, text: str) -> "ParsedFeed":
        """Last resort for badly broken feeds: pull fields out with regular expressions."""
        entries = []
        for block in re.findall(r"<(?:item|entry)(?:\s[^>]*)?>(.*?)</(?:item|entry)>", text, re.S | re.I):
            url = _tag_text(block, "link")
            if not url:
                match = re.search(r'<link[^>]*href=["\']([^"\']+)', block, re.I)
                url = match.group(1) if match else ""
            audio_url = _lenient_media_url("audio", block)
            video_url = _lenient_media_url("video", block)
            url = url.strip() or audio_url or video_url
            title = TextExtractor.extract(_tag_text(block, "title"))
            if url and title:
                entries.append(Entry(url, title,
                                     _summarise(*(_tag_text(block, name) for name in
                                                  ("description", "summary", "content", "content:encoded"))),
                                     _parse_date(_tag_text(block, "pubDate", "published", "updated", "dc:date")),
                                     audio_url,
                                     _parse_duration(_tag_text(block, "itunes:duration"))
                                     if audio_url or video_url else None,
                                     video_url,
                                     _parse_doi(url, _tag_text(block, "prism:doi"), _tag_text(block, "dc:identifier")),
                                     _kinds(_tag_text(block, "dc:type"), _tag_text(block, "prism:section"))))
        channel_title = re.search(r"<title(?:\s[^>]*)?>(.*?)</title>", text, re.S | re.I)
        return cls(TextExtractor.extract(channel_title.group(1)) if channel_title else "", entries)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _child(element: ElementTree.Element, *names: str) -> ElementTree.Element | None:
    for child in element:
        if _local(child.tag) in names:
            return child
    return None


def _text(element: ElementTree.Element, *names: str) -> str:
    child = _child(element, *names)
    if child is None:
        return ""
    # Atom content may be xhtml with child elements
    return "".join(child.itertext()).strip()


def _is_media(medium: str, media_type: str | None, url: str) -> bool:
    """Whether an enclosure holds `medium` ("audio" or "video"): by its MIME type, or by the
    file extension if it has none."""
    if media_type:
        return media_type.strip().lower().startswith(medium + "/")
    path = url.split("?", 1)[0].lower()
    return path.endswith(MEDIA_EXTENSIONS[medium])


def _rss_media_url(medium: str, item: ElementTree.Element) -> str:
    """The URL of an RSS item's first `<enclosure>` that holds `medium`, or ''."""
    for child in item:
        if _local(child.tag) == "enclosure" and _is_media(medium, child.get("type"), child.get("url", "")):
            return child.get("url", "").strip()
    return ""


def _lenient_media_url(medium: str, block: str) -> str:
    """The first enclosure that holds `medium` (RSS `<enclosure url>` or Atom
    `<link rel="enclosure" href>`) in feed XML."""
    for tag_name, attributes_text in re.findall(r"<(enclosure|link)(\s[^>]*)>", block, re.I):
        attributes = {name.lower(): html.unescape(value)
                      for name, _, value in re.findall(r'([\w:-]+)\s*=\s*(["\'])(.*?)\2', attributes_text)}
        if tag_name.lower() == "link" and attributes.get("rel") != "enclosure":
            continue
        address = (attributes.get("url") or attributes.get("href") or "").strip()
        if address and _is_media(medium, attributes.get("type"), address):
            return address
    return ""


def _parse_duration(text: str) -> float | None:
    """Seconds in an `itunes:duration`: plain seconds, MM:SS or HH:MM:SS."""
    parts = (text or "").strip().split(":")
    if not 1 <= len(parts) <= 3:
        return None
    try:
        seconds = 0.0
        for part in parts:
            seconds = seconds * 60 + float(part)
    except ValueError:
        return None
    return seconds if seconds > 0 else None


def _parse_doi(url: str, *identifiers: str) -> str:
    """The first DOI among an entry's identifiers (`prism:doi`, `dc:identifier`), without any "doi:"
    or resolver address before it. Otherwise the DOI in its `url`, as Springer's and PLOS's have; '' if
    there is none."""
    for identifier in identifiers:
        match = re.fullmatch(r"(?:doi:\s*|https?://(?:dx\.)?doi\.org/)?(10\.\d{4,9}/\S+)", identifier.strip(), re.I)
        if match:
            return match.group(1)
    match = re.search(r"(?:/article/|[?&]id=)(10\.\d{4,9}/[^?#&\s]+)", urllib.parse.unquote(url))
    return match.group(1) if match else ""


def _kinds(*labels: str) -> tuple[str, ...]:
    """An entry's labels (`dc:type`, `prism:section`) without the empty ones."""
    return tuple(label.strip() for label in labels if label.strip())


def _parse_date(text: str) -> float | None:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return email.utils.parsedate_to_datetime(text).timestamp()
    except (TypeError, ValueError, IndexError):
        pass
    try:
        parsed_date = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed_date.tzinfo is None:
            parsed_date = parsed_date.astimezone()
        return parsed_date.timestamp()
    except ValueError:
        return None


def _summarise(*markups: str) -> str:
    """Plain text of the longest of an entry's text fields, cut at a word boundary.

    Many feeds have a one-line description next to the whole article (RSS
    `content:encoded`, Atom `content`); the longer one tells the pre-filter more.
    """
    text = max((TextExtractor.extract(markup) for markup in markups if markup), key=len, default="")
    return text if len(text) <= SUMMARY_CHARACTERS else text[: SUMMARY_CHARACTERS - 1].rsplit(" ", 1)[0] + "…"


def _fix_entities(text: str) -> str:
    """Turn HTML-only named entities (&nbsp; &mdash; ...) into numeric ones XML accepts."""
    return re.sub(r"&([A-Za-z][A-Za-z0-9]*);", _numeric_entity, text)


def _numeric_entity(match: re.Match) -> str:
    name = match.group(1)
    if name in _XML_ENTITIES:
        return match.group(0)
    codepoint = html.entities.name2codepoint.get(name)
    return f"&#{codepoint};" if codepoint else "&amp;" + name + ";"


def _tag_text(block: str, *names: str) -> str:
    """Text of the first of the named tags found in a block of feed XML."""
    for name in names:
        match = re.search(rf"<{name}(?:\s[^>]*)?>(.*?)</{name}>", block, re.S | re.I)
        if match:
            value = match.group(1).strip()
            cdata = re.fullmatch(r"<!\[CDATA\[(.*)\]\]>", value, re.S)
            return cdata.group(1) if cdata else html.unescape(value)
    return ""
