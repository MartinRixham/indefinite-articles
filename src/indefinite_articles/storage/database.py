"""SQLite storage."""

import sqlite3
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, overload

from .article import DEFAULT_SECTION, Article

if TYPE_CHECKING:
    from ..fetching.entry import Entry
    from ..fetching.extract import ArticleContent
    from ..fetching.feeds import CacheValidators
    from ..fetching.youtube import VideoDetails
    from ..language_model.assistant import ArticleScore
    from ..ranking.ranker import DigestPick


@dataclass(frozen=True)
class SourceStatistics:
    likes: int = 0
    dislikes: int = 0

    @property
    def total(self) -> int:
        return self.likes + self.dislikes

    @property
    def smoothed_like_rate(self) -> float:
        """The like rate with a Beta(2,2) prior, so a source with few votes stays near 0.5."""
        return (self.likes + 2) / (self.total + 4)

    @property
    def bonus(self) -> float:
        """In [-1.5, 1.5], from how much the reader liked the source's articles."""
        return 3.0 * (self.smoothed_like_rate - 0.5)


@dataclass
class PendingFeedback:
    """Ratings (title, source, rating, comment rows) and general comments received since a time."""
    feedback: list[sqlite3.Row]
    comments: list[sqlite3.Row]


@dataclass(frozen=True)
class HourlyVolume:
    """The average number of new articles to embed that are fetched in each hour of the day
    (local time, 0 to 23)."""
    days: int                # how many days the averages cover; 0 without a full day of data
    averages: list[float]


KEEP_DAYS = 30  # how long articles that were neither sent nor rated are kept
FAILING_AFTER = 5  # consecutive failed fetches before a feed counts as failing in status reports

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    id INTEGER PRIMARY KEY,
    url TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    title_key TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    published REAL,
    fetched_at REAL NOT NULL,
    score REAL,
    reason TEXT,
    score_profile_id INTEGER,
    sent_digest_id INTEGER,
    content TEXT,
    content_status TEXT,
    category TEXT NOT NULL DEFAULT '',
    prefilter REAL,
    prefilter_version INTEGER,
    audio_url TEXT,
    duration REAL,
    feed_url TEXT NOT NULL DEFAULT '',
    apple_url TEXT,
    video_url TEXT,
    section TEXT NOT NULL DEFAULT 'articles',
    doi TEXT,
    open_access_url TEXT,
    live_stream INTEGER,        -- 1 for a live stream or its recording; NULL when unknown
    screenings TEXT             -- a film's, show's or exhibition's, soonest first: JSON [{time, venue, url, source}]
);
CREATE INDEX IF NOT EXISTS articles_title_key ON articles(title_key);
CREATE INDEX IF NOT EXISTS articles_fetched ON articles(fetched_at);

CREATE TABLE IF NOT EXISTS embeddings (
    article_id INTEGER PRIMARY KEY REFERENCES articles(id) ON DELETE CASCADE,
    vec BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS feeds (
    url TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    etag TEXT,
    last_modified TEXT,
    last_attempt REAL,
    last_success REAL,
    failures INTEGER NOT NULL DEFAULT 0,
    last_error TEXT NOT NULL DEFAULT '',
    next_attempt REAL NOT NULL DEFAULT 0,
    apple_id TEXT,              -- Apple Podcasts collection id; '' when Apple doesn't have the feed
    apple_checked_at REAL
);

CREATE TABLE IF NOT EXISTS digests (
    id INTEGER PRIMARY KEY,
    token TEXT NOT NULL UNIQUE,
    message_id TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS digest_items (
    digest_id INTEGER NOT NULL REFERENCES digests(id),
    position INTEGER NOT NULL,
    article_id INTEGER NOT NULL REFERENCES articles(id),
    PRIMARY KEY (digest_id, position)
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY,
    article_id INTEGER NOT NULL REFERENCES articles(id),
    rating INTEGER NOT NULL,          -- +1 like, -1 dislike, 0 comment only
    comment TEXT NOT NULL DEFAULT '',
    received_at REAL NOT NULL,
    UNIQUE (article_id)
);

CREATE TABLE IF NOT EXISTS general_comments (
    id INTEGER PRIMARY KEY,
    digest_id INTEGER,
    comment TEXT NOT NULL,
    received_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS profiles (
    id INTEGER PRIMARY KEY,
    text TEXT NOT NULL,
    created_at REAL NOT NULL,
    note TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS processed_messages (
    message_id TEXT PRIMARY KEY,
    processed_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


# Columns added to tables after they first shipped, for `Database._migrate`.
_ADDED_COLUMNS = {
    "articles": (("content", "TEXT"), ("content_status", "TEXT"), ("category", "TEXT NOT NULL DEFAULT ''"),
                 ("prefilter", "REAL"), ("prefilter_version", "INTEGER"), ("audio_url", "TEXT"),
                 ("duration", "REAL"), ("feed_url", "TEXT NOT NULL DEFAULT ''"), ("apple_url", "TEXT"),
                 ("video_url", "TEXT"), ("section", "TEXT NOT NULL DEFAULT 'articles'"),
                 ("doi", "TEXT"), ("open_access_url", "TEXT"), ("live_stream", "INTEGER"),
                 ("screenings", "TEXT")),
    "feeds": (("apple_id", "TEXT"), ("apple_checked_at", "REAL")),
}

# Columns that nothing read, dropped from existing databases by `Database._migrate`.
_DROPPED_COLUMNS = {
    "articles": ("foreign_language",),
    "digests": ("sent_at", "local_date"),
    "digest_items": ("exploratory",),
    "processed_messages": ("status",),
}


# SQL FROM and WHERE clauses for the articles still to be embedded; its parameter is the oldest
# timestamp wanted. Rated articles count whatever their age, as the classifier learns from them.
_FROM_UNEMBEDDED = (
    "FROM articles a LEFT JOIN embeddings e ON e.article_id = a.id WHERE e.article_id IS NULL AND ("
    " (a.sent_digest_id IS NULL AND COALESCE(a.published, a.fetched_at) >= ?)"
    " OR a.id IN (SELECT article_id FROM feedback WHERE rating != 0))"
)

# SQL condition on `articles`: no feedback has been recorded for the article.
_UNRATED = "id NOT IN (SELECT article_id FROM feedback)"


class Database:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, timeout=30)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA foreign_keys=ON")
        self._migrate()
        self.connection.executescript(SCHEMA)
        self.connection.commit()

    def _migrate(self):
        """Add columns introduced after 0.1.0 to existing databases, and drop unused ones."""
        for table, dropped in _DROPPED_COLUMNS.items():
            columns = {row["name"] for row in self.connection.execute(f"PRAGMA table_info({table})")}
            for name in dropped:
                if name in columns:
                    self.connection.execute(f"ALTER TABLE {table} DROP COLUMN {name}")
        for table, added in _ADDED_COLUMNS.items():
            columns = {row["name"] for row in self.connection.execute(f"PRAGMA table_info({table})")}
            if not columns:
                continue  # new table: SCHEMA creates it with every column
            for name, column_type in added:
                if name not in columns:
                    self.connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {column_type}")
                    if name == "section":  # until 0.4.12, these columns told the sections apart
                        self.connection.execute(
                            "UPDATE articles SET section = CASE WHEN audio_url IS NOT NULL THEN 'podcasts' "
                            "ELSE 'videos' END WHERE audio_url IS NOT NULL OR video_url IS NOT NULL")

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # -- state ---------------------------------------------------------------
    @overload
    def get_state(self, key: str) -> str | None: ...
    @overload
    def get_state(self, key: str, default: str) -> str: ...
    def get_state(self, key: str, default: str | None = None) -> str | None:
        row = self.connection.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def set_state(self, key: str, value: str) -> None:
        self.connection.execute(
            "INSERT INTO state(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )
        self.connection.commit()

    # -- profile -------------------------------------------------------------
    def current_profile(self) -> sqlite3.Row | None:
        return self.connection.execute("SELECT * FROM profiles ORDER BY id DESC LIMIT 1").fetchone()

    def add_profile(self, text: str, note: str = "") -> int:
        cursor = self.connection.execute(
            "INSERT INTO profiles(text, created_at, note) VALUES(?, ?, ?)",
            (text, time.time(), note),
        )
        self.connection.commit()
        assert cursor.lastrowid is not None  # set by every INSERT
        return cursor.lastrowid

    # -- articles ------------------------------------------------------------
    def add_article(self, entry: "Entry", source: str, category: str = "", feed_url: str = "",
                    section: str = DEFAULT_SECTION) -> bool:
        if self.connection.execute(
            "SELECT 1 FROM articles WHERE url=? OR (title_key=? AND title_key != '')",
            (entry.url, entry.title_key),
        ).fetchone():
            return False
        self.connection.execute(
            "INSERT INTO articles(url, title, title_key, summary, source, published, fetched_at,"
            " category, audio_url, duration, feed_url, video_url, section, doi)"
            " VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (entry.url, entry.title, entry.title_key, entry.summary, source, entry.published,
             time.time(), category, entry.audio_url or None, entry.duration, feed_url, entry.video_url or None,
             section, entry.doi or None),
        )
        return True

    def candidates(self, max_age_days: int, limit: int,
                   condition: str = "TRUE") -> list[Article]:
        """Unsent, unrated, recent articles that meet an SQL `condition` (such as
        `Sections.condition`), balanced across sources so a busy feed can't crowd out others."""
        cutoff = time.time() - max_age_days * 86400
        source_count = self.connection.execute(
            "SELECT COUNT(DISTINCT source) FROM articles WHERE sent_digest_id IS NULL "
            f"AND COALESCE(published, fetched_at) >= ? AND ({condition}) AND {_UNRATED}",
            (cutoff,)
        ).fetchone()[0] or 1
        per_source = max(5, -(-limit // source_count))
        return self._articles(
            "SELECT * FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY source "
            "  ORDER BY COALESCE(published, fetched_at) DESC) AS rn "
            "  FROM articles WHERE sent_digest_id IS NULL AND COALESCE(published, fetched_at) >= ?"
            f"  AND ({condition}) AND {_UNRATED}) "
            "WHERE rn <= ? ORDER BY rn, COALESCE(published, fetched_at) DESC LIMIT ?",
            (cutoff, per_source, limit),
        )

    def pool(self, max_age_days: int, limit: int = 50000, condition: str = "TRUE") -> list[Article]:
        """All unsent recent articles that meet an SQL `condition` (such as `Sections.wanted`),
        except those rated without being sent (with `rate`)."""
        cutoff = time.time() - max_age_days * 86400
        return self._articles(
            "SELECT * FROM articles WHERE sent_digest_id IS NULL "
            f"AND COALESCE(published, fetched_at) >= ? AND ({condition}) AND {_UNRATED} "
            "ORDER BY COALESCE(published, fetched_at) DESC LIMIT ?",
            (cutoff, limit),
        )

    def _articles(self, sql: str, parameters: Sequence[object]) -> list[Article]:
        """The articles a query returns; it must select every column of `articles`."""
        return [Article.from_row(row) for row in self.connection.execute(sql, parameters)]

    # -- embeddings ----------------------------------------------------------
    def unembedded(self, max_age_days: int, limit: int) -> list[Article]:
        """Recent unsent articles, and any rated article, that have no embedding yet."""
        return self._articles(
            f"SELECT a.* {_FROM_UNEMBEDDED} ORDER BY a.id DESC LIMIT ?",
            (time.time() - max_age_days * 86400, limit),
        )

    def count_unembedded(self, max_age_days: int) -> int:
        """How many articles `unembedded` would return without a limit."""
        return self.connection.execute(
            f"SELECT COUNT(*) {_FROM_UNEMBEDDED}", (time.time() - max_age_days * 86400,)
        ).fetchone()[0]

    def set_embedding(self, article_id: int, vector: bytes) -> None:
        self.connection.execute(
            "INSERT OR REPLACE INTO embeddings(article_id, vec) VALUES(?, ?)", (article_id, vector)
        )

    def vectors_of(self, article_ids: Iterable[int]) -> dict[int, bytes]:
        """The stored embedding of each of `article_ids` that has one."""
        ids = list(article_ids)
        out: dict[int, bytes] = {}
        for start in range(0, len(ids), 500):  # stay well under SQLite's parameter limit
            chunk = ids[start:start + 500]
            out.update((row[0], row[1]) for row in self.connection.execute(
                f"SELECT article_id, vec FROM embeddings WHERE article_id IN ({','.join('?' * len(chunk))})",
                chunk))
        return out

    def rated_vectors(self, rating: int, limit: int) -> list[bytes]:
        return [row[0] for row in self.connection.execute(
            "SELECT e.vec FROM feedback f JOIN embeddings e ON e.article_id = f.article_id "
            "WHERE f.rating = ? ORDER BY f.received_at DESC LIMIT ?", (rating, limit))]

    def training_vectors(self, limit: int) -> list[sqlite3.Row]:
        """(vec, rating, received_at) of the most recently liked or disliked articles."""
        return self.connection.execute(
            "SELECT e.vec, f.rating, f.received_at FROM feedback f "
            "JOIN embeddings e ON e.article_id = f.article_id WHERE f.rating != 0 "
            "ORDER BY f.received_at DESC LIMIT ?", (limit,)).fetchall()

    def prefilter_todo(self, max_age_days: int, version: int) -> list[sqlite3.Row]:
        cutoff = time.time() - max_age_days * 86400
        return self.connection.execute(
            "SELECT a.id, e.vec FROM articles a JOIN embeddings e ON e.article_id = a.id "
            "WHERE a.sent_digest_id IS NULL AND COALESCE(a.published, a.fetched_at) >= ? "
            "AND (a.prefilter_version IS NULL OR a.prefilter_version != ?)",
            (cutoff, version),
        ).fetchall()

    def set_prefilter(self, scores: dict[int, float], version: int) -> None:
        """Store pre-filter scores, keyed by article id, computed under `version`."""
        self.connection.executemany(
            "UPDATE articles SET prefilter=?, prefilter_version=? WHERE id=?",
            [(score, version, article_id) for article_id, score in scores.items()],
        )
        self.connection.commit()

    def feedback_signature(self) -> str:
        count, timestamp = self.connection.execute("SELECT COUNT(*), MAX(received_at) FROM feedback").fetchone()
        return f"{count}:{timestamp}"

    # -- feed fetch state ----------------------------------------------------
    def feed_states(self) -> dict[str, sqlite3.Row]:
        return {row["url"]: row for row in self.connection.execute("SELECT * FROM feeds")}

    def count_failing_feeds(self, urls: set[str]) -> int:
        """How many of the feeds at `urls` failed on their last `FAILING_AFTER` fetches, so that
        a brief outage (e.g. a site refusing a burst of requests) doesn't count. The table also
        keeps feeds that are no longer configured, so the caller says which ones count."""
        return sum(url in urls and state["failures"] >= FAILING_AFTER
                   for url, state in self.feed_states().items())

    def feed_ok(self, url: str, title: str, validators: "CacheValidators") -> None:
        now = time.time()
        self.connection.execute(
            "INSERT INTO feeds(url, title, etag, last_modified, last_attempt, last_success,"
            " failures, last_error, next_attempt) VALUES(?, ?, ?, ?, ?, ?, 0, '', 0) "
            "ON CONFLICT(url) DO UPDATE SET title=CASE WHEN excluded.title != '' "
            " THEN excluded.title ELSE feeds.title END, etag=excluded.etag,"
            " last_modified=excluded.last_modified, last_attempt=excluded.last_attempt,"
            " last_success=excluded.last_success, failures=0, last_error='', next_attempt=0",
            (url, title, validators.etag, validators.last_modified, now, now),
        )

    def feed_failed(self, url: str, error: str, base_interval: float) -> None:
        now = time.time()
        row = self.connection.execute("SELECT failures FROM feeds WHERE url=?", (url,)).fetchone()
        failures = (row["failures"] if row else 0) + 1
        # Retry transient errors next cycle, then back off exponentially up to a day.
        delay = 0 if failures < 2 else min(86400, base_interval * 2 ** min(failures - 1, 8))
        self.connection.execute(
            "INSERT INTO feeds(url, last_attempt, failures, last_error, next_attempt)"
            " VALUES(?, ?, ?, ?, ?) ON CONFLICT(url) DO UPDATE SET"
            " last_attempt=excluded.last_attempt, failures=excluded.failures,"
            " last_error=excluded.last_error, next_attempt=excluded.next_attempt",
            (url, now, failures, error[:300], now + delay),
        )

    def set_feed_apple_id(self, url: str, apple_id: str) -> None:
        """Record the feed's Apple Podcasts collection id ('' for not found) and when it was looked up."""
        self.connection.execute("UPDATE feeds SET apple_id=?, apple_checked_at=? WHERE url=?",
                                (apple_id, time.time(), url))

    def feed_episodes(self, feed_url: str, limit: int) -> list[Article]:
        """The feed's newest stored podcast episodes, sent or not."""
        return self._articles(
            "SELECT * FROM articles WHERE feed_url=? AND audio_url IS NOT NULL "
            "ORDER BY COALESCE(published, fetched_at) DESC LIMIT ?", (feed_url, limit))

    def set_apple_url(self, article_id: int, url: str) -> None:
        self.connection.execute("UPDATE articles SET apple_url=? WHERE id=?", (url, article_id))

    def set_open_access_url(self, article_id: int, url: str) -> None:
        self.connection.execute("UPDATE articles SET open_access_url=? WHERE id=?", (url, article_id))

    def set_video_details(self, article_id: int, details: "VideoDetails") -> None:
        self.connection.execute("UPDATE articles SET duration=COALESCE(?, duration), live_stream=? WHERE id=?",
                                (details.duration, int(details.live_stream), article_id))

    def set_screenings(self, url: str, screenings: str, summary: str, now: float) -> None:
        """Store a film's coming screenings (JSON) and its summary. Being listed `now` also makes it as
        fresh as an article published now, so it stays a candidate for as long as it is showing."""
        self.connection.execute("UPDATE articles SET screenings=?, summary=?, published=? WHERE url=?",
                                (screenings, summary, now, url))

    def refresh_listing(self, entry: "Entry", section: str, screenings: str) -> None:
        """Bring a stored show or exhibition up to date with `entry`, recognised by its `title_key`."""
        self.connection.execute(
            "UPDATE OR IGNORE articles SET url=?, summary=?, published=?, screenings=? WHERE section=? AND title_key=?",
            (entry.url, entry.summary, entry.published, screenings, section, entry.title_key))

    def drop_old_listings(self, section: str, before: float) -> None:
        """Delete the section's listings last refreshed `before` a time. Those sent or rated stay, as
        replies refer to them and ratings are training data, but without their text."""
        self.connection.execute(
            f"DELETE FROM articles WHERE section=? AND published < ? AND sent_digest_id IS NULL AND {_UNRATED}",
            (section, before))
        self.connection.execute("UPDATE articles SET summary='', screenings=NULL WHERE section=? AND published < ?",
                                (section, before))

    def clear_screenings(self, section: str) -> None:
        self.connection.execute("UPDATE articles SET screenings=NULL WHERE section=? AND screenings IS NOT NULL",
                                (section,))

    def articles_per_source(self, days: int) -> dict[str, int]:
        cutoff = time.time() - days * 86400
        return {row[0]: row[1] for row in self.connection.execute(
            "SELECT source, COUNT(*) FROM articles WHERE fetched_at >= ? GROUP BY source",
            (cutoff,))}

    def hourly_volume(self, max_age_days: int, max_days: int = KEEP_DAYS) -> HourlyVolume:
        """Average new articles to embed per hour of the day, over the last `max_days` whole days
        or since the first fetch if that is more recent.

        Articles count in the hour they were fetched, as the ranking round that embeds them
        follows the fetch. Those already older than `max_age_days` by then don't count, since
        `unembedded` leaves them out. `prune` deletes older articles, so `max_days` is at most
        `KEEP_DAYS`.
        """
        now = time.time()
        first_fetch = self.connection.execute("SELECT MIN(fetched_at) FROM articles").fetchone()[0]
        days = min(max_days, KEEP_DAYS, int((now - first_fetch) // 86400)) if first_fetch is not None else 0
        if days < 1:
            return HourlyVolume(0, [0.0] * 24)
        counts = {row["hour"]: row["items"] for row in self.connection.execute(
            "SELECT CAST(strftime('%H', fetched_at, 'unixepoch', 'localtime') AS INTEGER) AS hour, "
            "COUNT(*) AS items FROM articles WHERE fetched_at >= ? AND fetched_at < ? "
            "AND COALESCE(published, fetched_at) >= fetched_at - ? GROUP BY hour",
            (now - days * 86400, now, max_age_days * 86400))}
        return HourlyVolume(days, [counts.get(hour, 0) / days for hour in range(24)])

    def set_content(self, content: "ArticleContent") -> None:
        self.connection.execute(
            "UPDATE articles SET content=?, content_status=? WHERE id=?",
            (content.text or "", content.status, content.article_id),
        )

    def set_score(self, article_id: int, result: "ArticleScore", profile_id: int) -> None:
        self.connection.execute(
            "UPDATE articles SET score=?, reason=?, score_profile_id=? WHERE id=?",
            (result.score, result.reason, profile_id, article_id),
        )

    def rated_examples(self, rating: int, limit: int) -> list[sqlite3.Row]:
        return self.connection.execute(
            "SELECT a.title, a.source, f.comment FROM feedback f "
            "JOIN articles a ON a.id = f.article_id WHERE f.rating = ? "
            "ORDER BY f.received_at DESC LIMIT ?",
            (rating, limit),
        ).fetchall()

    def source_statistics(self) -> dict[str, SourceStatistics]:
        rows = self.connection.execute(
            "SELECT a.source, SUM(f.rating > 0) AS likes, SUM(f.rating < 0) AS dislikes "
            "FROM feedback f JOIN articles a ON a.id = f.article_id GROUP BY a.source"
        ).fetchall()
        return {row["source"]: SourceStatistics(row["likes"] or 0, row["dislikes"] or 0) for row in rows}

    def prune(self, keep_days: int = KEEP_DAYS) -> int:
        """Clear out data older than `keep_days` that nothing uses any more; returns the articles deleted.

        Old articles that were neither sent nor rated are deleted. The rest stay, since replies
        refer to sent ones and rated ones are training data, but lose their full text (only
        scoring reads it) and, unless rated, their embedding (only rated ones are re-embedded
        or trained on).
        """
        cutoff = time.time() - keep_days * 86400
        # Embeddings first: databases from before 0.3 lack the cascade on older rows.
        self.connection.execute(
            "DELETE FROM embeddings WHERE article_id IN (SELECT id FROM articles "
            "WHERE fetched_at < ? AND id NOT IN (SELECT article_id FROM feedback WHERE rating != 0))",
            (cutoff,)
        )
        deleted = self.connection.execute(
            f"DELETE FROM articles WHERE sent_digest_id IS NULL AND fetched_at < ? AND {_UNRATED}", (cutoff,)
        ).rowcount
        self.connection.execute(
            "UPDATE articles SET content=NULL WHERE content IS NOT NULL AND fetched_at < ?", (cutoff,)
        )
        self.connection.execute(
            "DELETE FROM processed_messages WHERE processed_at < ?", (cutoff,)
        )
        self.connection.commit()
        # SQLite reuses the freed pages, so the file stops growing; truncating the WAL
        # returns the space it took while the deletes were written.
        self.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.connection.execute("PRAGMA optimize")
        return deleted

    # -- digests -------------------------------------------------------------
    def record_digest(self, token: str, message_id: str, picks: "list[DigestPick]") -> int:
        cursor = self.connection.execute(
            "INSERT INTO digests(token, message_id) VALUES(?, ?)", (token, message_id)
        )
        digest_id = cursor.lastrowid
        assert digest_id is not None  # set by every INSERT
        for position, pick in enumerate(picks, start=1):
            article_id = pick.article.id
            self.connection.execute(
                "INSERT INTO digest_items(digest_id, position, article_id) VALUES(?, ?, ?)",
                (digest_id, position, article_id),
            )
            self.connection.execute("UPDATE articles SET sent_digest_id=? WHERE id=?", (digest_id, article_id))
        self.connection.commit()
        return digest_id

    def find_digest(self, token: str | None = None, message_ids: Sequence[str] = ()) -> sqlite3.Row | None:
        if token:
            row = self.connection.execute("SELECT * FROM digests WHERE token=?", (token,)).fetchone()
            if row:
                return row
        for reply_id in message_ids:
            row = self.connection.execute(
                "SELECT * FROM digests WHERE message_id=?", (reply_id.strip(),)
            ).fetchone()
            if row:
                return row
        return None

    def digest_items(self, digest_id: int) -> list[Article]:
        """The digest's articles, in the order the email listed them."""
        return self._articles(
            "SELECT a.* FROM digest_items di "
            "JOIN articles a ON a.id = di.article_id WHERE di.digest_id=? ORDER BY di.position",
            (digest_id,),
        )

    # -- feedback ------------------------------------------------------------
    def add_feedback(self, article_id: int, rating: int, comment: str) -> None:
        self.connection.execute(
            "INSERT INTO feedback(article_id, rating, comment, received_at) VALUES(?, ?, ?, ?) "
            "ON CONFLICT(article_id) DO UPDATE SET rating=excluded.rating, "
            "comment=excluded.comment, received_at=excluded.received_at",
            (article_id, rating, comment, time.time()),
        )

    def feedback_since(self, timestamp: float) -> PendingFeedback:
        feedback = self.connection.execute(
            "SELECT a.title, a.source, f.rating, f.comment FROM feedback f "
            "JOIN articles a ON a.id = f.article_id WHERE f.received_at > ? "
            "ORDER BY f.received_at",
            (timestamp,),
        ).fetchall()
        comments = self.connection.execute(
            "SELECT comment FROM general_comments WHERE received_at > ? ORDER BY received_at",
            (timestamp,),
        ).fetchall()
        return PendingFeedback(feedback, comments)

    def add_general_comment(self, digest_id: int | None, comment: str) -> None:
        self.connection.execute(
            "INSERT INTO general_comments(digest_id, comment, received_at) VALUES(?, ?, ?)",
            (digest_id, comment, time.time()),
        )

    def message_processed(self, message_id: str) -> bool:
        return bool(self.connection.execute(
            "SELECT 1 FROM processed_messages WHERE message_id=?", (message_id,)
        ).fetchone())

    def mark_message(self, message_id: str, commit: bool = True) -> None:
        self.connection.execute(
            "INSERT OR REPLACE INTO processed_messages(message_id, processed_at) VALUES(?, ?)",
            (message_id, time.time()),
        )
        if commit:
            self.connection.commit()

    def _count(self, sql: str) -> int:
        """The single number a `SELECT COUNT(*)` query returns."""
        return self.connection.execute(sql).fetchone()[0]

    def count_articles(self, condition: str) -> int:
        """How many stored articles meet an SQL condition."""
        return self._count(f"SELECT COUNT(*) FROM articles WHERE {condition}")

    def statistics(self) -> dict:
        return {
            "articles": self._count("SELECT COUNT(*) FROM articles"),
            "unsent_scored": self._count(
                "SELECT COUNT(*) FROM articles WHERE sent_digest_id IS NULL AND score IS NOT NULL"
            ),
            "embedded": self._count("SELECT COUNT(*) FROM embeddings"),
            "full_text": self._count("SELECT COUNT(*) FROM articles WHERE content_status = 'ok'"),
            "full_text_failed": self._count(
                "SELECT COUNT(*) FROM articles WHERE content_status NOT IN ('ok', 'empty')"
            ),
            "digests": self._count("SELECT COUNT(*) FROM digests"),
            "likes": self._count("SELECT COUNT(*) FROM feedback WHERE rating > 0"),
            "dislikes": self._count("SELECT COUNT(*) FROM feedback WHERE rating < 0"),
            "profile_versions": self._count("SELECT COUNT(*) FROM profiles"),
        }
