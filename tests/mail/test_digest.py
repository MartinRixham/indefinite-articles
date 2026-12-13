import unittest
from datetime import date

from indefinite_articles.config import Config
from indefinite_articles.mail import mailer, reply_handling
from indefinite_articles.mail.digest import TEMPLATES, TOKEN_PREFIX, Digest
from indefinite_articles.ranking.ranker import DigestPick
from indefinite_articles.storage.article import Article


def make_items() -> list[DigestPick]:
    return [
        DigestPick(Article(1, "https://ex.com/1?a=1&b=2", "Rust & <b>", summary="A summary.", source="Blog",
                           reason="fits"), False),
        DigestPick(Article(2, "https://ex.com/2", "Other", source="News"), True),
    ]


def make_items_with_podcast() -> list[DigestPick]:
    return make_items() + [
        DigestPick(Article(3, "https://pod.example.com/3", "Episode", source="Pod",
                           audio_url="https://cdn.example.com/3.mp3", duration=3000.0,
                           apple_url="https://podcasts.apple.com/us/podcast/episode/id1?i=3", section="podcasts"), False),
    ]


def make_items_with_video() -> list[DigestPick]:
    page = "https://www.youtube.com/watch?v=abc"
    return make_items_with_podcast() + [
        DigestPick(Article(4, page, "Film", source="Channel", section="videos"), False),
        DigestPick(Article(5, "https://tv.example.com/5", "Show", source="TV",
                           video_url="https://cdn.example.com/5.mp4", duration=600.0, section="videos"), False),
    ]


class DigestDefaultsTests(unittest.TestCase):
    def test_token_is_random_hex_that_replies_can_find(self) -> None:
        tokens = {Digest([]).token for _ in range(20)}
        self.assertEqual(len(tokens), 20)
        self.assertTrue(all(len(token) == 8 and int(token, 16) >= 0 for token in tokens))
        self.assertTrue(all(reply_handling.TOKEN_RE.fullmatch(TOKEN_PREFIX + token) for token in tokens))

    def test_day_is_today(self) -> None:
        self.assertEqual(Digest([]).day, date.today())

    def test_note_and_debug_are_empty(self) -> None:
        digest = Digest(make_items())
        self.assertEqual(digest.note, "")
        self.assertIsNone(digest.debug)


class DigestPropertyTests(unittest.TestCase):
    def test_digest_id(self) -> None:
        self.assertEqual(Digest([], token="abcd1234").digest_id, "rec:abcd1234")

    def test_subject(self) -> None:
        digest = Digest([], token="abcd1234", day=date(2026, 11, 4))
        self.assertEqual(digest.subject, "Your reading list for Wednesday 04 November 2026 [rec:abcd1234]")


class DigestTextBodyTests(unittest.TestCase):
    def test_items(self) -> None:
        text = Digest(make_items(), token="abcd1234").text_body()
        self.assertEqual(text.split("\n--\n")[0],
                         "Today's 2 recommendations\n\n"
                         "1. Rust & <b>\n   Blog\n   https://ex.com/1?a=1&b=2\n   Why: fits\n   A summary.\n\n"
                         "2. Other\n   News  · something different\n   https://ex.com/2\n")

    def test_footer_has_instructions_and_digest_id(self) -> None:
        text = Digest(make_items(), token="abcd1234").text_body()
        self.assertIn((TEMPLATES / "instructions.txt").read_text().strip(), text)
        self.assertTrue(text.endswith("digest-id: rec:abcd1234"))

    def test_no_runs_of_blank_lines(self) -> None:
        self.assertNotIn("\n\n\n", Digest(make_items()).text_body())

    def test_note(self) -> None:
        self.assertIn("Heads <up>", Digest(make_items(), note="Heads <up>").text_body())

    def test_empty_reason_left_out_and_long_blurb_shortened(self) -> None:
        items = [DigestPick(Article(1, "https://e/1", "T", source="S", reason="", content="word " * 100), False)]
        text = Digest(items).text_body()
        self.assertNotIn("Why:", text)
        self.assertIn("…", text)

    def test_debug(self) -> None:
        text = Digest(make_items(), debug=["line one", "line <two>"]).text_body()
        self.assertIn("-- debug --\nline one\nline <two>", text)

    def test_no_debug_section_without_debug_lines(self) -> None:
        self.assertNotIn("-- debug --", Digest(make_items()).text_body())
        self.assertNotIn("-- debug --", Digest(make_items(), debug=[]).text_body())


    def test_podcast_section_after_articles(self) -> None:
        text = Digest(make_items_with_podcast(), token="abcd1234").text_body()
        self.assertIn("   https://ex.com/2\n\nPodcast episodes\n\n"
                      "3. Episode\n   Pod  · 50 min\n   https://pod.example.com/3\n"
                      "   Listen: https://cdn.example.com/3.mp3\n"
                      "   Apple Podcasts: https://podcasts.apple.com/us/podcast/episode/id1?i=3\n\n--\n", text)

    def test_no_podcast_section_without_episodes(self) -> None:
        self.assertNotIn("Podcast episodes", Digest(make_items()).text_body())
        self.assertNotIn("Listen", Digest(make_items()).text_body())
        self.assertNotIn("Apple Podcasts", Digest(make_items()).text_body())

    def test_video_section_after_podcasts(self) -> None:
        text = Digest(make_items_with_video(), token="abcd1234").text_body()
        self.assertLess(text.index("Podcast episodes"), text.index("Videos"))
        self.assertIn("\n\nVideos\n\n4. Film\n   Channel\n   https://www.youtube.com/watch?v=abc\n\n"
                      "5. Show\n   TV  · 10 min\n   https://tv.example.com/5\n"
                      "   Video file: https://cdn.example.com/5.mp4\n\n--\n", text)

    def test_no_video_section_without_videos(self) -> None:
        self.assertNotIn("Video", Digest(make_items_with_podcast()).text_body())


class DigestHtmlBodyTests(unittest.TestCase):
    def test_escaped_and_optional_lines_dropped(self) -> None:
        body = Digest(make_items(), note="Heads <up>", token="abcd1234").html_body()
        self.assertIn("Rust &amp; &lt;b&gt;", body)
        self.assertIn('href="https://ex.com/1?a=1&amp;b=2"', body)
        self.assertIn("Heads &lt;up&gt;", body)
        self.assertIn("rec:abcd1234", body)
        self.assertEqual(body.count("Why:"), 1)
        self.assertEqual(body.count("something different"), 1)
        self.assertNotIn("$", body)

    def test_podcast_section(self) -> None:
        body = Digest(make_items_with_podcast()).html_body()
        self.assertEqual(body.count("Podcast episodes</h3>"), 1)
        self.assertLess(body.index("https://ex.com/2"), body.index("Podcast episodes"))
        self.assertIn('<a href="https://cdn.example.com/3.mp3"', body)
        self.assertIn("Pod · 50 min", body)
        self.assertEqual(body.count("Listen"), 1)
        self.assertIn('<a href="https://podcasts.apple.com/us/podcast/episode/id1?i=3"', body)
        self.assertEqual(body.count("Apple Podcasts"), 1)
        self.assertNotIn("Podcast episodes", Digest(make_items()).html_body())

    def test_video_section(self) -> None:
        body = Digest(make_items_with_video()).html_body()
        self.assertEqual(body.count("Videos</h3>"), 1)
        self.assertLess(body.index("Podcast episodes"), body.index("Videos</h3>"))
        self.assertEqual(body.count("Watch (video file)"), 1)
        self.assertNotIn("Videos", Digest(make_items_with_podcast()).html_body())

    def test_debug_escaped(self) -> None:
        body = Digest(make_items(), debug=["line <two>"]).html_body()
        self.assertIn("debug</summary>", body)
        self.assertIn("line &lt;two&gt;", body)

    def test_no_debug_section_without_debug_lines(self) -> None:
        self.assertNotIn("debug</summary>", Digest(make_items()).html_body())


class DigestMessageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = Config()
        self.config.email.sender, self.config.email.to = "Bot <bot@example.org>", "you@example.com"

    def test_headers(self) -> None:
        digest = Digest(make_items(), token="0123abcd")
        message = digest.message(self.config)
        self.assertEqual(message["Subject"], digest.subject)
        self.assertEqual(message["X-Indefinite-Articles-Digest"], "0123abcd")
        self.assertEqual(message["From"], "Bot <bot@example.org>")
        self.assertEqual(message["To"], "you@example.com")
        self.assertTrue(message["Message-ID"])

    def test_bodies(self) -> None:
        digest = Digest(make_items(), note="Heads <up>", debug=["line <two>"])
        message = digest.message(self.config)
        self.assertEqual(mailer.part_text(message).rstrip("\n"), digest.text_body())
        self.assertEqual(mailer.part_text(message, "html").rstrip("\n"), digest.html_body())


if __name__ == "__main__":
    unittest.main()
