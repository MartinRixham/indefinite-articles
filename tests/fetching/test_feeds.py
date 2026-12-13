import gzip
import threading
import time
import unittest
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from indefinite_articles.config import Config
from indefinite_articles.fetching import feeds, parsed_feed
from indefinite_articles.fetching.entry import Entry
from indefinite_articles.fetching.feed import Feed
from indefinite_articles.fetching.parsed_feed import ParsedFeed
from indefinite_articles.storage.database import Database


def rss(*items: str, title: str = "Channel") -> bytes:
    return (f'<?xml version="1.0"?><rss version="2.0"><channel><title>{title}</title>'
            + "".join(items) + "</channel></rss>").encode()


def item(title: str, url: str, published: str = "") -> str:
    date = f"<pubDate>{published}</pubDate>" if published else ""
    return f"<item><title>{title}</title><link>{url}</link>{date}</item>"


class Server(BaseHTTPRequestHandler):
    """/plain, /gzip and /not-modified (304 whenever a validator is sent)."""
    body = rss(item("One", "https://example.com/1"))
    requests: list = []

    def log_message(self, format: str, *args: object):
        pass

    def do_GET(self):
        Server.requests.append((self.path, dict(self.headers)))
        if self.path == "/always-304":
            self.send_response(304)
            self.end_headers()
            return
        if self.path == "/not-modified" and self.headers.get("If-Modified-Since"):
            self.send_response(304)
            self.end_headers()
            return
        body = gzip.compress(Server.body) if self.path == "/gzip" else Server.body
        self.send_response(200)
        if self.path == "/gzip":
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Last-Modified", "Mon, 02 Nov 2026 10:00:00 GMT")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def title_key(title: str) -> str:
    return Entry("https://example.com/", title, "", None).title_key


class TitleKeyTests(unittest.TestCase):
    def test_normalises(self):
        self.assertEqual(title_key("Rust 1.90: What's New?"), "rust190whatsnew")
        self.assertEqual(title_key("Rust 1.90 — what’s new"), title_key("RUST 1.90: WHATS NEW"))
        self.assertEqual(title_key("Hello, World"), "helloworld")

    def test_length_capped(self):
        self.assertEqual(len(title_key("word " * 100)), 120)


class ParseFeedTests(unittest.TestCase):
    def test_rss_1_rdf(self):
        data = b"""<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns="http://purl.org/rss/1.0/"
         xmlns:dc="http://purl.org/dc/elements/1.1/">
<channel><title>RDF feed</title></channel>
<item><title>First</title><link>https://example.com/first</link><dc:date>2026-11-02T08:00:00Z</dc:date></item>
</rdf:RDF>"""
        parsed = ParsedFeed.parse(data)
        title, entries = parsed.title, parsed.entries
        self.assertEqual(title, "RDF feed")
        self.assertEqual([entry.url for entry in entries], ["https://example.com/first"])
        self.assertEqual(entries[0].published, datetime(2026, 11, 2, 8, tzinfo=timezone.utc).timestamp())

    def test_skips_entries_without_url_or_title(self):
        data = rss(item("", "https://example.com/untitled"),
                   '<item><title>No link</title><guid isPermaLink="false">id-1</guid></item>',
                   item("Kept", "https://example.com/kept"))
        self.assertEqual([entry.title for entry in ParsedFeed.parse(data).entries], ["Kept"])

    def test_long_summary_truncated_at_word(self):
        summary = "word " * (parsed_feed.SUMMARY_CHARACTERS // 4)
        data = rss(f"<item><title>T</title><link>https://e/1</link><description>{summary}</description></item>")
        result = ParsedFeed.parse(data).entries[0].summary
        self.assertLessEqual(len(result), parsed_feed.SUMMARY_CHARACTERS)
        self.assertTrue(result.endswith("word…"))

    def test_longest_text_field_used(self) -> None:
        body = "Full article text. " * 20
        data = rss('<item xmlns:content="http://purl.org/rss/1.0/modules/content/">'
                   "<title>T</title><link>https://e/1</link><description>Teaser.</description>"
                   f"<content:encoded><![CDATA[<p>{body}</p>]]></content:encoded></item>",
                   item("Short", "https://e/2"))
        first, second = ParsedFeed.parse(data).entries
        self.assertEqual(first.summary, body.strip())
        self.assertEqual(second.summary, "")

    def test_longest_text_field_used_leniently(self) -> None:
        body = "Full article text. " * 20
        data = ("<rss><channel><item><title>T</title><link>https://e/1</link>"
                "<description>Teaser &broken;</description>"
                f"<content:encoded><![CDATA[<p>{body}</p>]]></content:encoded></item>").encode()
        self.assertEqual(ParsedFeed.parse(data).entries[0].summary, body.strip())

    def test_dates(self):
        data = rss(item("A", "https://e/a", "Mon, 02 Nov 2026 10:00:00 GMT"),
                   item("B", "https://e/b", "not a date"))
        first, second = ParsedFeed.parse(data).entries
        self.assertEqual(first.published, datetime(2026, 11, 2, 10, tzinfo=timezone.utc).timestamp())
        self.assertIsNone(second.published)

    def test_byte_order_mark_and_atom_content(self):
        data = (b'\xef\xbb\xbf<feed xmlns="http://www.w3.org/2005/Atom"><title>A</title>'
                b'<entry><title type="html">&lt;b&gt;Bold&lt;/b&gt;</title><link href="https://e/1"/>'
                b'<content type="xhtml"><div xmlns="http://www.w3.org/1999/xhtml"><p>Body</p></div></content>'
                b'<published>2026-11-02T08:00:00+00:00</published></entry></feed>')
        parsed = ParsedFeed.parse(data)
        title, entries = parsed.title, parsed.entries
        self.assertEqual((title, entries[0].title, entries[0].summary), ("A", "Bold", "Body"))

    def test_rss_podcast_episodes(self) -> None:
        data = rss(
            '<item xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"><title>With page</title>'
            "<link>https://pod.example.com/1</link><itunes:duration>1:02:03</itunes:duration>"
            '<enclosure url="https://cdn.example.com/1.mp3" type="audio/mpeg" length="1"/></item>',
            '<item xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"><title>Audio only</title>'
            "<guid>opaque-id-2</guid><itunes:duration>2700</itunes:duration>"
            '<enclosure url="https://cdn.example.com/2.m4a?x=1"/></item>',
            '<item><title>Picture</title><link>https://e/3</link>'
            '<enclosure url="https://cdn.example.com/3.jpg" type="image/jpeg"/></item>')
        entries = ParsedFeed.parse(data).entries
        self.assertEqual([(entry.url, entry.audio_url, entry.duration) for entry in entries], [
            ("https://pod.example.com/1", "https://cdn.example.com/1.mp3", 3723.0),
            ("https://cdn.example.com/2.m4a?x=1", "https://cdn.example.com/2.m4a?x=1", 2700.0),
            ("https://e/3", "", None),
        ])

    def test_read_aloud_audio_in_article_feed_is_not_an_episode(self) -> None:
        data = rss('<item><title>Narrated</title><link>https://e/1</link>'
                   '<enclosure url="https://cdn.example.com/voiceover.mp3" type="audio/mpeg"/></item>',
                   item("Plain", "https://e/2"))
        self.assertEqual([entry.audio_url for entry in ParsedFeed.parse(data).entries], ["", ""])

    def test_read_aloud_audio_on_most_articles_is_not_an_episode(self) -> None:
        narrated = [f'<item><title>Story {index}</title><link>https://e/{index}</link>'
                    f'<enclosure url="https://e/uploads/voice_{index}.mp3" type="audio/mpeg"/></item>'
                    for index in range(4)]
        entries = ParsedFeed.parse(rss(*narrated, item("Bulletin", "https://e/bulletin"))).entries
        self.assertEqual([entry.audio_url for entry in entries], [""] * 5)  # no podcast namespace

    def test_podcast_feed_without_durations(self) -> None:
        episodes = [f'<item><title>Episode {index}</title><link>https://pod/{index}</link>'
                    f'<enclosure url="https://cdn.example.com/{index}.mp3" type="audio/mpeg"/></item>'
                    for index in range(4)]
        data = rss(*episodes, item("Announcement", "https://pod/news")).replace(
            b"<rss ", b'<rss xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd" ')
        entries = ParsedFeed.parse(data).entries
        self.assertEqual(sum(bool(entry.audio_url) for entry in entries), 4)  # 4 of 5 have audio

    def test_atom_podcast_episode(self) -> None:
        data = (b'<feed xmlns="http://www.w3.org/2005/Atom" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">'
                b'<title>A</title><entry><title>Episode</title>'
                b'<link href="https://pod.example.com/1"/>'
                b'<link rel="enclosure" type="audio/mpeg" href="https://cdn.example.com/1.mp3"/></entry></feed>')
        entry = ParsedFeed.parse(data).entries[0]
        self.assertEqual((entry.url, entry.audio_url, entry.duration),
                         ("https://pod.example.com/1", "https://cdn.example.com/1.mp3", None))

    def test_youtube_feed(self) -> None:
        data = (b'<feed xmlns="http://www.w3.org/2005/Atom" xmlns:media="http://search.yahoo.com/mrss/">'
                b'<title>Channel</title><entry><title>Film</title>'
                b'<link rel="alternate" href="https://www.youtube.com/watch?v=abc"/>'
                b'<media:group><media:title>Film</media:title>'
                b'<media:description>What it is about.</media:description></media:group></entry></feed>')
        entry = ParsedFeed.parse(data).entries[0]
        self.assertEqual((entry.video_url, entry.summary), ("https://www.youtube.com/watch?v=abc", "What it is about."))

    def test_youtube_shorts_left_out(self) -> None:
        data = rss(item("Short", "https://www.youtube.com/shorts/abc"), item("Film", "https://www.youtube.com/watch?v=def"))
        self.assertEqual([entry.title for entry in ParsedFeed.parse(data).entries], ["Film"])

    def test_video_enclosures(self) -> None:
        enclosure = '<enclosure url="https://cdn.example.com/1.mp4" type="video/mp4"/>'
        duration = '<itunes:duration xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">10:00</itunes:duration>'
        episode = f"<item><title>Show</title><link>https://tv/1</link>{duration}{enclosure}</item>"
        clip = f"<item><title>News</title><link>https://news/1</link>{enclosure}</item>"
        entry = ParsedFeed.parse(rss(episode)).entries[0]
        self.assertEqual((entry.url, entry.video_url, entry.duration),
                         ("https://tv/1", "https://cdn.example.com/1.mp4", 600.0))
        self.assertEqual(ParsedFeed.parse(rss(clip)).entries[0].video_url, "")  # a clip in an article
        broken = rss(episode.replace("Show", "Show &broken; <b>"))
        self.assertEqual(ParsedFeed.parse(broken).entries[0].video_url, "https://cdn.example.com/1.mp4")

    def test_podcast_episode_on_video_page_stays_a_podcast_episode(self) -> None:
        data = rss('<item xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"><title>Episode</title>'
                   '<link>https://youtu.be/abc</link><itunes:duration>10:00</itunes:duration>'
                   '<enclosure url="https://cdn.example.com/1.mp3" type="audio/mpeg"/></item>')
        entry = ParsedFeed.parse(data).entries[0]
        self.assertEqual((entry.audio_url, entry.video_url), ("https://cdn.example.com/1.mp3", ""))

    def test_podcast_episode_parsed_leniently(self) -> None:
        data = ("<rss><channel><item><title>Episode &broken;</title><itunes:duration>12:30</itunes:duration>"
                '<enclosure length="1" type="audio/mpeg" url="https://cdn.example.com/1.mp3?a=1&amp;b=2" />'
                "</item>").encode()
        entry = ParsedFeed.parse(data).entries[0]
        self.assertEqual((entry.url, entry.audio_url, entry.duration),
                         ("https://cdn.example.com/1.mp3?a=1&b=2", "https://cdn.example.com/1.mp3?a=1&b=2", 750.0))

    def test_durations(self) -> None:
        for text, expected in (("90", 90.0), ("01:30", 90.0), ("1:00:00", 3600.0), ("", None), ("0", None),
                               ("about an hour", None), ("1:2:3:4", None)):
            with self.subTest(text=text):
                self.assertEqual(parsed_feed._parse_duration(text), expected)

    def test_unparseable(self):
        with self.assertRaises(Exception):
            ParsedFeed.parse(b"this is not xml at all")


class FetchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        Server.requests.clear()

    def test_update_all_sends_stored_validators(self):
        config = Config()
        config.feeds = [Feed(url=self.base + "/not-modified")]
        database = Database(":memory:")
        self.addCleanup(database.close)
        self.assertEqual(feeds.update_all(config, database), 1)
        state = database.feed_states()[self.base + "/not-modified"]
        self.assertEqual(state["last_modified"], "Mon, 02 Nov 2026 10:00:00 GMT")
        database.feed_ok(self.base + "/not-modified", "", feeds.CacheValidators('"tag"', "yesterday"))
        self.assertEqual(feeds.update_all(config, database), 0)  # 304: nothing new
        headers = Server.requests[-1][1]
        self.assertEqual((headers["If-None-Match"], headers["If-Modified-Since"]), ('"tag"', "yesterday"))
        self.assertTrue(headers["User-Agent"].startswith("indefinite-articles/"))
        state = database.feed_states()[self.base + "/not-modified"]
        self.assertEqual((state["etag"], state["last_modified"], state["failures"]), ('"tag"', "yesterday", 0))

    def test_fetch_decompresses_gzip(self):
        self.assertEqual(feeds.fetch(self.base + "/gzip"), Server.body)

    def test_fetch_rejects_unexpected_not_modified(self):
        with self.assertRaisesRegex(ValueError, "304"):
            feeds.fetch(self.base + "/always-304")

    def test_update_all_keeps_newest_items_and_names_source(self):
        original = Server.body
        Server.body = rss(item("Old", "https://e/old", "Mon, 02 Nov 2026 08:00:00 GMT"),
                          item("New", "https://e/new", "Mon, 02 Nov 2026 10:00:00 GMT"),
                          item("Middle", "https://e/middle", "Mon, 02 Nov 2026 09:00:00 GMT"),
                          title="Feed title")
        self.addCleanup(setattr, Server, "body", original)
        config = Config()
        config.feeds = [Feed(url=self.base + "/plain", max_items=2),
                        Feed(url=self.base + "/gzip", name="Named")]
        database = Database(":memory:")
        self.addCleanup(database.close)
        # The first feed keeps its 2 newest; the second adds only the story not already stored.
        self.assertEqual(feeds.update_all(config, database), 3)
        rows = database.connection.execute("SELECT title, source FROM articles").fetchall()
        self.assertEqual({row["title"]: row["source"] for row in rows},
                         {"New": "Feed title", "Middle": "Feed title", "Old": "Named"})
        self.assertEqual(database.feed_states()[self.base + "/plain"]["title"], "Feed title")

    def test_update_all_respects_stop_and_next_attempt(self):
        config = Config()
        config.feeds = [Feed(url=self.base + "/plain")]
        database = Database(":memory:")
        self.addCleanup(database.close)
        stop = threading.Event()
        stop.set()
        self.assertEqual(feeds.update_all(config, database, stop=stop), 0)
        self.assertEqual(Server.requests, [])
        database.connection.execute("INSERT INTO feeds(url, next_attempt) VALUES(?, ?)",
                                    (self.base + "/plain", time.time() + 3600))
        self.assertEqual(feeds.update_all(config, database), 0)
        self.assertEqual(Server.requests, [])


if __name__ == "__main__":
    unittest.main()
