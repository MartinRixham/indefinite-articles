import unittest
import urllib.parse

from indefinite_articles.mail.digest import Digest
from indefinite_articles.ranking.ranker import DigestPick
from indefinite_articles.sections.foreign_section import ForeignSection
from indefinite_articles.storage.article import Article


class ForeignSectionTests(unittest.TestCase):
    def test_translate_link_escapes_the_address(self) -> None:
        url = "https://example.com/straße?id=1&page=a%20b#top"
        link, = ForeignSection().links(Article(1, url, "Titel", section="foreign"))
        parts = urllib.parse.urlsplit(link.url)
        self.assertEqual((parts.hostname, parts.path), ("translate.google.com", "/translate"))
        self.assertEqual(urllib.parse.parse_qs(parts.query), {"sl": ["auto"], "tl": ["en"], "u": [url]})

    def test_digest(self) -> None:
        digest = Digest([DigestPick(Article(1, "https://e/1", "Story", source="News"), False),
                         DigestPick(Article(2, "https://g/1", "Titel", source="Zeitung", section="foreign"), False)])
        self.assertIn("\n\nIn other languages\n\n2. Titel\n   Zeitung\n   https://g/1\n"
                      "   In English: https://translate.google.com/translate?sl=auto&tl=en&u=https%3A%2F%2Fg%2F1\n",
                      digest.text_body())
        self.assertEqual(digest.html_body().count("Read in English (Google Translate)</a>"), 1)


if __name__ == "__main__":
    unittest.main()
