import unittest

from indefinite_articles.fetching.entry import Entry
from indefinite_articles.fetching.parsed_feed import ParsedFeed
from indefinite_articles.sections.journal_news import is_journal_news


class JournalNewsTests(unittest.TestCase):
    def test_recognised(self) -> None:
        for doi, title, kinds, expected in (
            ("10.1038/d41586-026-1", "Briefing Chat", (), True),
            ("10.1038/s41586-026-1", "A paper", (), False),
            ("10.1038/s41586-026-2", "Author Correction: A paper", (), True),
            ("10.1103/abc", "Erratum: A paper", ("article",), True),
            ("10.1038/s41586-026-3", "Correction of refractive error", (), False),
            ("10.1056/NEJMe1", "An editorial", (), True),
            ("10.1056/NEJMcpc1", "A case", (), False),
            ("10.1056/NEJMoa1", "A trial", (), False),
            ("10.1126/science.1", "A paper", ("Research Article",), False),
            ("10.1126/science.2", "News", ("In Depth",), True),
            ("10.1126/science.3", "Commentary", ("Perspective",), True),
            ("10.1016/j.neuron.1", "A review", ("Perspective",), False),
            ("10.1126/sciimmunol.1", "Pick", ("Editors’ Choice",), True),
            ("10.1103/def", "Essay", ("article", "Editorials, Essays, and Announcements"), True),
            ("10.1002/1", "Cover", ("COVER PICTURE",), True),
            ("", "A newspaper's leader", ("Editorial",), False),  # not from a journal
        ):
            with self.subTest(doi=doi, title=title):
                entry = Entry("https://j/1", title, "", None, doi=doi, kinds=kinds)
                self.assertEqual(is_journal_news(entry), expected)

    def test_left_out_of_feeds(self) -> None:
        items = "".join(f"<item><title>{kind}</title><link>https://j/{kind}</link><dc:type>{kind}</dc:type>"
                        "<prism:doi>10.1126/science.1</prism:doi></item>" for kind in ("Review", "Editorial"))
        for data in (f'<rss xmlns:dc="http://dc/" xmlns:prism="http://prism/"><channel>{items}</channel></rss>',
                     f"<rss><channel>{items}<broken></channel></rss>"):  # parsed leniently
            self.assertEqual([entry.title for entry in ParsedFeed.parse(data.encode()).entries], ["Review"])


if __name__ == "__main__":
    unittest.main()
