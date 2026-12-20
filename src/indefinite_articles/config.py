"""Configuration loading (TOML)."""

import logging
import os
import re
import tomllib
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import cast

from .config_section import ConfigError, copy_settings, secret
from .email_config import EmailConfig
from .fetching.feed import Feed
from .llm_config import LLMConfig
from .storage.article import DEFAULT_SECTION

DEFAULT_CONFIG_PATH = "/etc/indefinite-articles/indefinite-articles.toml"
DEFAULTS_FILE_NAME = "defaults.toml"  # optional, next to the config file; the config file overrides it

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TimeOfDay:
    hour: int
    minute: int

    def has_passed(self, now: datetime) -> bool:
        """True from this time of day until midnight."""
        return (now.hour, now.minute) >= (self.hour, self.minute)

    def next_after(self, now: datetime) -> datetime:
        """The next occurrence of this time of day, strictly after `now`."""
        at = now.replace(hour=self.hour, minute=self.minute, second=0, microsecond=0)
        return at if at > now else at + timedelta(days=1)


@dataclass
class Config:
    database: str = "/var/lib/indefinite-articles/indefinite-articles.db"
    digest_time: str = "07:00"
    max_per_source: int = 3
    diversity: float = 3.0         # score points taken off for overlapping an article already picked
    same_source_penalty: float = 1.5  # score points taken off for each pick already from the same source
    max_article_age_days: int = 3
    rescore_top: int = 30          # after a profile change, rescore only this many top-ranked articles
    feeds_dir: str = "feeds.d"     # relative to the config file
    exclude_categories: list[str] = field(default_factory=list)
    fetch_concurrency: int = 16
    fetch_interval_minutes: int = 60
    poll_interval_minutes: int = 5
    fetch_full_articles: bool = True
    article_chars: int = 4000
    fetch_workers: int = 4
    allow_private_addresses: bool = False
    interests: str = ""
    data_thistle_token: str = ""   # for theatre and exhibitions; empty: there are none
    llm: LLMConfig = field(default_factory=LLMConfig)
    email: EmailConfig = field(default_factory=EmailConfig)
    feeds: list[Feed] = field(default_factory=list)
    section_settings: dict[type, object] = field(default_factory=dict)  # by class; read with `settings`

    def settings[Settings](self, settings_type: type[Settings]) -> Settings:
        """The settings that a section of the digest declares in its `Section.settings_type`."""
        return cast(Settings, self.section_settings.setdefault(settings_type, settings_type()))

    @property
    def digest_hour_minute(self) -> TimeOfDay:
        match = re.fullmatch(r"(\d{1,2}):(\d{2})", self.digest_time.strip())
        if not match or int(match.group(1)) > 23 or int(match.group(2)) > 59:
            raise ConfigError(f"digest_time must be HH:MM, got {self.digest_time!r}")
        return TimeOfDay(int(match.group(1)), int(match.group(2)))

    def next_digest_time(self) -> float:
        """When the next digest is due (epoch seconds), always in the future.

        Long-running work (LLM requests, the hourly job) must be finished by then.
        """
        return self.digest_hour_minute.next_after(datetime.now()).timestamp()

    def next_fetch_time(self, now: datetime) -> datetime:
        """The next scheduled feed fetch, strictly after `now`.

        Fetches run every fetch_interval_minutes on a schedule lined up with
        digest_time, so the last fetch before the digest starts a whole interval
        earlier: the most time to rank what it brings before the digest cuts LLM
        requests off. (A fetch at digest_time itself is for the next digest.)
        """
        interval = timedelta(minutes=max(1, self.fetch_interval_minutes))
        digest = self.digest_hour_minute.next_after(now)
        # The earliest digest - steps * interval that is still after now.
        steps = -((now - digest) // interval) - 1
        return digest - steps * interval

    def problems(self) -> list[str]:
        """Human-readable problems that would stop the daemon working."""
        problems = []
        if not self.feeds:
            problems.append("no feeds configured (add files to feeds.d/ or [[feeds]] entries)")
        if not self.email.to or not self.email.sender:
            problems.append("email.to and email.from must be set")
        if not self.email.smtp.host:
            problems.append("email.smtp.host is not set")
        if not self.email.imap.host:
            problems.append("email.imap.host is not set (replies will not be read)")
        return problems


def _read_toml(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text())
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path}: {error}") from None


def _merge(defaults: dict, overrides: dict) -> dict:
    """`overrides` on top of `defaults`; tables are merged key by key, anything else is replaced."""
    merged = dict(defaults)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load(path: str | os.PathLike | None = None) -> Config:
    """Load the config file, on top of defaults.toml in the same directory if there is one.

    defaults.toml holds the packaged default settings. Users who leave it unedited get the
    updated values with each upgrade; any setting can be overridden in the config file.
    """
    from .sections import SECTIONS  # the sections import this module
    path = Path(path or os.environ.get("INDEFINITE_ARTICLES_CONFIG", DEFAULT_CONFIG_PATH))
    raw = _read_toml(path)
    base = path.parent
    defaults_path = base / DEFAULTS_FILE_NAME
    if defaults_path.is_file():
        raw = _merge(_read_toml(defaults_path), raw)

    general = raw.get("general", {})
    config = Config()
    copy_settings(config, general, (
        "database", "digest_time", "max_per_source", "diversity", "same_source_penalty", "max_article_age_days",
        "rescore_top",
        "fetch_interval_minutes", "poll_interval_minutes", "fetch_full_articles", "article_chars", "fetch_workers",
        "allow_private_addresses", "feeds_dir", "fetch_concurrency",
    ))
    for section in SECTIONS:
        section_settings = config.settings(section.settings_type)
        copy_settings(section_settings, general, vars(section_settings))
    config.exclude_categories = [category.lower() for category in general.get("exclude_categories", [])]
    config.data_thistle_token = secret(general, "data_thistle_token", base)
    config.interests = raw.get("profile", {}).get("interests", "").strip()

    config.llm = LLMConfig.from_section(raw.get("llm", {}), base)
    config.llm.claude_directory = str(Path(config.database).absolute().parent / "claude-code")
    config.email = EmailConfig.from_section(raw.get("email", {}), base)

    feeds: list[Feed] = []
    for feed in raw.get("feeds", []):
        if isinstance(feed, str):
            feeds.append(Feed(url=feed))
        elif feed.get("url"):
            feeds.append(Feed.from_table(feed))
    feeds_path = Path(config.feeds_dir)
    if not feeds_path.is_absolute():
        feeds_path = base / feeds_path
    feeds += _load_feed_dir(feeds_path)
    seen = set()
    for feed in feeds:
        if feed.url in seen or feed.category.lower() in config.exclude_categories:
            continue
        if feed.section not in SECTIONS.names:
            raise ConfigError(f"feed {feed.url}: unknown section {feed.section!r} (use {', '.join(SECTIONS.names)})")
        seen.add(feed.url)
        config.feeds.append(feed)
    _warn_about_unmatched_exclusions(general.get("exclude_categories", []), feeds)

    config.digest_hour_minute  # validate
    return config


def _warn_about_unmatched_exclusions(excluded: Iterable[str], feeds: Iterable[Feed]) -> None:
    """Log the `exclude_categories` entries that name no feed's category (a typo, say)."""
    categories = {feed.category.lower() for feed in feeds}
    unmatched = [category for category in excluded if category.lower() not in categories]
    if unmatched:
        log.warning("exclude_categories: no feed has the category %s; `indefinite-articles feeds "
                    "--categories` lists them", ", ".join(repr(category) for category in unmatched))


def _parse_opml(data: bytes) -> list[Feed]:
    """Feeds from an OPML file; the enclosing outline gives the category (its title) and the section."""
    body = ElementTree.fromstring(data).find("body")
    return list(_opml_feeds(body, "", DEFAULT_SECTION)) if body is not None else []


def _opml_feeds(element: ElementTree.Element, category: str, section: str) -> Iterator[Feed]:
    for outline in element:
        if outline.tag != "outline":
            continue
        if outline.get("xmlUrl"):
            yield Feed.from_outline(outline, category, section)
        else:
            label = outline.get("title") or outline.get("text") or ""
            yield from _opml_feeds(outline, label.strip() or category, outline.get("section", section))


def _parse_feed_list(text: str) -> list[Feed]:
    """Plain list: one feed per line, `URL [name]`; `# Category` lines set the category."""
    out, category = [], ""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            category = line.lstrip("#").strip()
            continue
        out.append(Feed.from_line(line, category))
    return out


def _load_feed_dir(path: Path) -> list[Feed]:
    if not path.is_dir():
        return []
    feeds: list[Feed] = []
    for file_path in sorted(path.iterdir()):
        try:
            if file_path.suffix.lower() in (".opml", ".xml"):
                feeds += _parse_opml(file_path.read_bytes())
            elif file_path.suffix.lower() == ".txt":
                feeds += _parse_feed_list(file_path.read_text())
        except (OSError, ElementTree.ParseError, UnicodeDecodeError) as error:
            raise ConfigError(f"{file_path}: {error}") from None
    return feeds
