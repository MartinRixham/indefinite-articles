import unittest

from indefinite_articles.mail.digest import Digest
from indefinite_articles.ranking.ranker import DigestPick
from indefinite_articles.sections.journal_section import JournalSection
from indefinite_articles.storage.article import Article


class JournalSectionTests(unittest.TestCase):
    def test_links(self) -> None:
        for article, expected in (
            (Article(1, "https://j/1", "Title", doi="10.1000/1", open_access_url="https://free/1"),
             [("Free copy", "https://free/1")]),
            (Article(1, "https://j/1", "Cats & dogs", doi="10.1000/1"),
             [("Find a copy", "https://scholar.google.com/scholar?q=Cats+%26+dogs")]),
            (Article(1, "https://arxiv.org/abs/1", "Title"), []),
        ):
            with self.subTest(article=article):
                self.assertEqual([(link.label, link.url) for link in JournalSection().links(article)], expected)

    def test_digest(self) -> None:
        paper = Article(1, "https://j/1", "Title", source="Nature", section="journals", doi="10.1000/1",
                        open_access_url="https://free/1")
        digest = Digest([DigestPick(paper, False)])
        self.assertIn("Research papers\n\n1. Title\n   Nature\n   https://j/1\n   Free copy: https://free/1\n",
                      digest.text_body())
        self.assertIn("Free copy</a>", digest.html_body())


if __name__ == "__main__":
    unittest.main()
