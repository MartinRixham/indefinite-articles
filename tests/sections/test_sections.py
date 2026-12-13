import tempfile
import time
import unittest
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

from indefinite_articles.config import Config, load
from indefinite_articles.fetching.entry import Entry
from indefinite_articles.fetching.parsed_feed import ParsedFeed
from indefinite_articles.language_model.assistant import Assistant
from indefinite_articles.mail.digest import Digest
from indefinite_articles.ranking import ranker
from indefinite_articles.sections import SECTIONS
from indefinite_articles.sections.section import Link, Quota
from indefinite_articles.storage.article import Article
from indefinite_articles.storage.database import Database

AUDIO, VIDEO = "https://cdn.example.com/1.mp3", "https://cdn.example.com/1.mp4"
PAGE = "https://example.com/1"


@dataclass
class PaperSettings:
    papers_per_digest: int = 1


class PaperSection:
    """A section the program doesn't have: articles in the category "Papers"."""
    heading = "Papers"
    plural = "papers"
    activity = "study a paper"
    settings_type = PaperSettings
    condition = "category = 'Papers'"

    def skips(self, entry: Entry) -> bool:
        return entry.title == "Call for papers"

    def mark_entries(self, entries: Sequence[Entry], feed_data: bytes) -> None:
        for entry in entries:
            entry.title = entry.title.removeprefix("[paper] ")

    def holds(self, article: Article) -> bool:
        return article.category == "Papers"

    def quota(self, config: Config) -> Quota:
        return Quota(10, config.settings(PaperSettings).papers_per_digest, 0)

    def prompt_line(self, article: Article) -> str:
        return "Format: paper"

    def has_page(self, article: Article) -> bool:
        return False

    def links(self, article: Article) -> list[Link]:
        return [Link("PDF", "Read the PDF", article.url + ".pdf")]

    def complete(self, config: Config, database: Database, articles: Sequence[Article]) -> list[Article]:
        return list(articles)


class SectionsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.database = Database(":memory:")
        self.addCleanup(self.database.close)

    def test_section_of_agrees_with_the_sql_condition(self) -> None:
        main, podcasts, videos, foreign = SECTIONS
        for index, (audio_url, video_url) in enumerate((("", ""), (AUDIO, ""), ("", VIDEO), (AUDIO, VIDEO))):
            self.database.add_article(Entry(f"https://e/{index}", f"Title {index}", "", None, audio_url=audio_url,
                                            video_url=video_url), "Source")
        self.database.add_article(Entry("https://e/4", "Title 4", "", None, foreign_language=True), "Source")
        articles = sorted(self.database.pool(3), key=lambda article: article.id)
        self.assertEqual([SECTIONS.section_of(article) for article in articles],
                         [main, podcasts, videos, podcasts, foreign])
        for section, group in SECTIONS.split_articles(articles):
            with self.subTest(section=section.plural):
                matching = self.database.candidates(3, 10, SECTIONS.condition(section))
                self.assertEqual({article.id for article in matching}, {article.id for article in group})
        self.assertEqual(SECTIONS.counts(self.database),
                         {"podcast episodes": 2, "videos": 1, "foreign-language articles": 1})

    def test_links_and_page(self) -> None:
        _, podcasts, videos, _ = SECTIONS
        for section, article, expected, has_page in (
            (podcasts, Article(1, PAGE, "Title", audio_url=AUDIO, apple_url="https://apple"),
             [AUDIO, "https://apple"], True),
            (podcasts, Article(1, AUDIO, "Title", audio_url=AUDIO), [], False),  # the title already links to it
            (videos, Article(1, PAGE, "Title", video_url=VIDEO), [VIDEO], True),
            (videos, Article(1, VIDEO, "Title", video_url=VIDEO), [], False),
        ):
            with self.subTest(article=article):
                self.assertEqual([link.url for link in section.links(article)], expected)
                self.assertEqual(section.has_page(article), has_page)


class NewSectionTests(unittest.TestCase):
    """A new section needs nothing but its class and an entry in `SECTIONS`."""

    def setUp(self) -> None:
        self.database = Database(":memory:")
        self.addCleanup(self.database.close)
        patch = mock.patch.object(SECTIONS, "others", (*SECTIONS.others, PaperSection()))
        patch.start()
        self.addCleanup(patch.stop)

    def test_shortlist_and_digest(self) -> None:
        for index in range(3):
            self.database.add_article(Entry(f"https://p/{index}", f"Paper {index}", "", time.time()),
                                      "Journal", "Papers")
        self.database.add_article(Entry("https://e/1", "Story", "", time.time()), "News")
        config = Config()
        config.settings(PaperSettings).papers_per_digest = 2
        self.assertEqual([article.source for article in ranker.shortlist(config, self.database)],
                         ["News"] + ["Journal"] * 3)
        picks = ranker.select(config, self.database)
        self.assertEqual([pick.article.source for pick in picks], ["News", "Journal", "Journal"])
        digest = Digest(picks)
        self.assertIn(f"\n\nPapers\n\n2. {picks[1].article.title}\n", digest.text_body())
        self.assertIn(f"   PDF: {picks[1].article.url}.pdf\n", digest.text_body())
        self.assertIn("Papers</h3>", digest.html_body())
        self.assertEqual(digest.html_body().count("Read the PDF</a>"), 2)
        self.assertEqual(SECTIONS.counts(self.database)["papers"], 3)

    def test_settings_are_read_from_the_config_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "config.toml")
            path.write_text("[general]\npapers_per_digest = 4\n")
            config = load(path)
        self.assertEqual(config.settings(PaperSettings).papers_per_digest, 4)
        self.assertEqual(Config().settings(PaperSettings).papers_per_digest, 1)

    def test_feed_entries(self) -> None:
        data = (b"<rss><channel><item><title>[paper] Antennas</title><link>https://p/1</link></item>"
                b"<item><title>Call for papers</title><link>https://p/2</link></item></channel></rss>")
        self.assertEqual([entry.title for entry in ParsedFeed.parse(data).entries], ["Antennas"])

    def test_prompt(self) -> None:
        llm = mock.Mock()
        llm.chat_json.return_value = {"score": 5, "reason": "r"}
        Assistant(llm).score_article("", Article(1, PAGE, "Title", source="Journal", category="Papers"))
        system, user = llm.chat_json.call_args.args
        self.assertIn("want to read an article (or listen to a podcast episode, or watch a video, "
                      "or read a translated foreign-language article, or study a paper),",
                      system)
        self.assertIn("Source: Journal (Papers)\nFormat: paper\n", user)


if __name__ == "__main__":
    unittest.main()
