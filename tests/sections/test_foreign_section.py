import time
import unittest
import urllib.parse

from indefinite_articles.config import Config
from indefinite_articles.fetching.entry import Entry
from indefinite_articles.mail.digest import Digest
from indefinite_articles.ranking import ranker
from indefinite_articles.sections.foreign_section import ForeignSection, ForeignSettings
from indefinite_articles.storage.article import Article
from indefinite_articles.storage.database import Database

GERMAN = "Die Regierung will das Gesetz nicht ändern und hofft auf eine Einigung mit den Ländern."
ENGLISH = "The government will not change the law and hopes to reach an agreement with the states."


def marks(*entries: Entry) -> list[bool]:
    ForeignSection().mark_entries(entries, b"")
    return [entry.foreign_language for entry in entries]


def entry_with(title: str, summary: str = "", audio_url: str = "", video_url: str = "") -> Entry:
    return Entry("https://example.com/", title, summary, None, audio_url=audio_url, video_url=video_url)


class MarkEntriesTests(unittest.TestCase):
    def test_feed_that_mixes_languages(self) -> None:
        self.assertEqual(marks(entry_with("Gesetz", GERMAN), entry_with("Law", ENGLISH)), [True, False])

    def test_short_entry_goes_by_the_rest_of_its_feed(self) -> None:
        short = "Kernel Panic"
        self.assertEqual(marks(entry_with("Gesetz", GERMAN), entry_with(short)), [True, True])
        self.assertEqual(marks(entry_with("Law", ENGLISH), entry_with(short)), [False, False])
        self.assertEqual(marks(entry_with(short)), [False])

    def test_feed_of_short_titles_is_judged_as_a_whole(self) -> None:
        self.assertEqual(marks(entry_with("Streit um Gesetz"), entry_with("Regierung und Länder"),
                               entry_with("Einigung nicht möglich")), [True] * 3)

    def test_episodes_and_videos_are_left_to_their_sections(self) -> None:
        self.assertEqual(marks(entry_with("Folge", GERMAN, audio_url="https://e/1.mp3"),
                               entry_with("Film", GERMAN, video_url="https://e/1.mp4")), [False, False])

    def test_no_entries(self) -> None:
        self.assertEqual(marks(), [])


class ForeignDigestTests(unittest.TestCase):
    def test_translate_link_escapes_the_address(self) -> None:
        url = "https://example.com/straße?id=1&page=a%20b#top"
        link, = ForeignSection().links(Article(1, url, "Titel", foreign_language=1))
        parts = urllib.parse.urlsplit(link.url)
        self.assertEqual((parts.hostname, parts.path), ("translate.google.com", "/translate"))
        self.assertEqual(urllib.parse.parse_qs(parts.query), {"sl": ["auto"], "tl": ["en"], "u": [url]})

    def test_section_quota_and_link_in_the_digest(self) -> None:
        with Database(":memory:") as database:
            for index in range(3):
                database.add_article(Entry(f"https://g/{index}", f"Titel {index}", GERMAN, time.time(),
                                           foreign_language=True), "Zeitung")
            database.add_article(Entry("https://e/1", "Story", ENGLISH, time.time()), "News")
            config = Config()
            config.settings(ForeignSettings).foreign_per_digest = 2
            picks = ranker.select(config, database)
            self.assertEqual([pick.article.source for pick in picks], ["News", "Zeitung", "Zeitung"])
            digest = Digest(picks)
            self.assertIn("\n\nIn other languages\n\n2. Titel", digest.text_body())
            self.assertEqual(digest.text_body().count("In English: https://translate.google.com/translate?"), 2)
            self.assertEqual(digest.html_body().count("Read in English (Google Translate)</a>"), 2)
            config.settings(ForeignSettings).foreign_per_digest = 0
            self.assertEqual([pick.article.source for pick in ranker.select(config, database)], ["News"])


if __name__ == "__main__":
    unittest.main()
