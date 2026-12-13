import json
import threading
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from indefinite_articles.config import Config
from indefinite_articles.fetching import open_access
from indefinite_articles.fetching.entry import Entry
from indefinite_articles.fetching.parsed_feed import ParsedFeed
from indefinite_articles.sections.journal_section import JournalSection, JournalSettings
from indefinite_articles.storage.article import Article
from indefinite_articles.storage.database import Database

FREE = "https://repository.example.edu/1"


class FakeOpenAlex(BaseHTTPRequestHandler):
    """Answers /works/doi:X with `locations[X]` as the best open-access location; records each DOI."""
    locations: dict[str, object] = {}
    requests: list[str] = []
    status = 200

    def do_GET(self) -> None:
        doi = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path).removeprefix("/works/doi:")
        FakeOpenAlex.requests.append(doi)
        if FakeOpenAlex.status != 200 or doi not in FakeOpenAlex.locations:
            self.send_error(FakeOpenAlex.status if FakeOpenAlex.status != 200 else 404)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"best_oa_location": FakeOpenAlex.locations[doi]}).encode())

    def log_message(self, format: str, *args: object) -> None:
        pass


class OpenAccessTests(unittest.TestCase):
    def setUp(self) -> None:
        FakeOpenAlex.locations, FakeOpenAlex.requests, FakeOpenAlex.status = {}, [], 200
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAlex)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        patch = mock.patch.object(open_access, "WORKS_URL", f"http://127.0.0.1:{server.server_address[1]}/works")
        patch.start()
        self.addCleanup(patch.stop)
        self.config = Config()
        self.database = Database(":memory:")
        self.addCleanup(self.database.close)

    def _papers(self, *identifiers: str) -> list[Article]:
        for index, doi in enumerate(identifiers):
            self.database.add_article(Entry(f"https://journal/{index}", f"Paper {index}", "", None, doi=doi),
                                      "Journal", section="journals")
        self.database.connection.commit()
        return self._stored()

    def _stored(self) -> list[Article]:
        return sorted(self.database.pool(3), key=lambda article: article.id)

    def test_free_copies(self) -> None:
        FakeOpenAlex.locations = {
            "10.1016/S0140-6736(26)1": {"landing_page_url": FREE, "pdf_url": FREE + ".pdf"},
            "10.1000/pdf": {"landing_page_url": None, "pdf_url": FREE + ".pdf"},
            "10.1000/closed": None,
            "10.1000/odd": {"landing_page_url": "javascript:alert(1)"},
        }
        papers = self._papers("10.1000/unknown", "", *FakeOpenAlex.locations)
        completed = JournalSection().complete(self.config, self.database, papers)
        self.assertEqual([article.open_access_url for article in completed],
                         [None, None, FREE, FREE + ".pdf", None, None])
        self.assertEqual(self._stored(), completed)
        self.assertEqual(FakeOpenAlex.requests, ["10.1000/unknown", *FakeOpenAlex.locations])

    def test_stops_when_refused(self) -> None:
        FakeOpenAlex.status = 429
        papers = self._papers("10.1000/1", "10.1000/2")
        with self.assertLogs(open_access.log, "WARNING"):
            self.assertEqual(JournalSection().complete(self.config, self.database, papers), papers)
        self.assertEqual(len(FakeOpenAlex.requests), 1)

    def test_time_budget(self) -> None:
        papers = self._papers("10.1000/1")
        with mock.patch.object(open_access, "TIME_BUDGET", -1), self.assertLogs(open_access.log, "WARNING"):
            self.assertEqual(open_access.add_links(self.database, papers), {})
        self.assertEqual(FakeOpenAlex.requests, [])

    def test_turned_off(self) -> None:
        self.config.settings(JournalSettings).open_access_links = False
        papers = self._papers("10.1000/1")
        self.assertEqual(JournalSection().complete(self.config, self.database, papers), papers)
        self.assertEqual(FakeOpenAlex.requests, [])


class FeedIdentifierTests(unittest.TestCase):
    def test_doi_of_entries(self) -> None:
        for markup, expected in (
            ("<dc:identifier>doi:10.1038/s1</dc:identifier>", "10.1038/s1"),
            ("<dc:identifier>10.1016/S0140-6736(26)1</dc:identifier>", "10.1016/S0140-6736(26)1"),
            ("<dc:identifier>article-7</dc:identifier><prism:doi>10.1038/s2</prism:doi>", "10.1038/s2"),
            ("<prism:doi>https://doi.org/10.1038/s3</prism:doi>", "10.1038/s3"),
            ("<dc:identifier>https://example.com/4</dc:identifier>", ""),
            ("", ""),
        ):
            item = f"<title>Paper</title><link>https://j/1</link>{markup}"
            namespaces = 'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:prism="http://prism/"'
            with self.subTest(markup=markup):
                for data in (f"<rss {namespaces}><channel><item>{item}</item></channel></rss>",
                             f"<rss><channel><item>{item}</item><broken></channel></rss>"):  # parsed leniently
                    entry, = ParsedFeed.parse(data.encode()).entries
                    self.assertEqual(entry.doi, expected)

    def test_doi_in_the_address(self) -> None:
        for url, expected in (
            ("https://link.springer.com/article/10.1007/s00222-026-1", "10.1007/s00222-026-1"),
            ("https://journals.plos.org/plosone/article?id=10.1371/journal.pone.1", "10.1371/journal.pone.1"),
            ("https://example.com/article/10-best-phones", ""),
        ):
            with self.subTest(url=url):
                data = f"<rss><channel><item><title>Paper</title><link>{url}</link></item></channel></rss>"
                entry, = ParsedFeed.parse(data.encode()).entries
                self.assertEqual(entry.doi, expected)


if __name__ == "__main__":
    unittest.main()
