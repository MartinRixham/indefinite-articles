import json
import time
import unittest
from unittest import mock

from indefinite_articles.config import Config
from indefinite_articles.fetching import cinema_listings
from indefinite_articles.ranking import ranker
from indefinite_articles.sections.film_section import FilmSection, FilmSettings
from indefinite_articles.storage.article import Article
from indefinite_articles.storage.database import Database

DAY = 86400


def showing(identifier: int, title: str, *performances: dict, **changes: object) -> dict:
    return {"category": "movie", "title": title.upper(),
            "overview": {"directors": ["Ann Lee"], "actors": ["Bo Ek"], "categories": ["Drama"], "duration": 5400000},
            "performances": list(performances),
            "themoviedb": {"id": identifier, "title": title, "releaseDate": "1961-02-03", "summary": "TMDB's text"},
            **changes}


def performance(days: float, url: str = "https://book/1", sold_out: bool = False, source: str = "") -> dict:
    return {"time": (time.time() + days * DAY) * 1000, "bookingUrl": url, "status": {"soldOut": sold_out},
            "format": {"source": source} if source else {}}


class CinemaListingsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.database = Database(":memory:")
        self.addCleanup(self.database.close)
        self.config = Config()
        self.config.settings(FilmSettings).films_per_digest = 2
        self.release = "1"
        self.venues: dict[str, list[dict] | None] = {}  # None: its file can't be downloaded
        self.requests: list[str] = []
        patch = mock.patch.object(cinema_listings, "fetch", self._fetch)
        patch.start()
        self.addCleanup(patch.stop)

    def _fetch(self, url: str) -> bytes:
        self.requests.append(url)
        if url == cinema_listings.LATEST_URL:
            return json.dumps({"releases": {"data": {"tag": self.release}}}).encode()
        if url == cinema_listings.INDEX_URL:
            venues = {name: {"name": name, "type": "Cinema", "data": f"/datasets/venues/{name}.json"}
                      for name in self.venues}
            venues["pub"] = {"name": "pub", "type": "Pub & Bar", "data": "/datasets/venues/pub.json"}
            return json.dumps({"venues": venues}).encode()
        showings = self.venues[url.rpartition("/")[2].removesuffix(".json")]
        if showings is None:
            raise OSError("down")
        return json.dumps(showings).encode()

    def _update(self) -> int:
        return FilmSection().fetch(self.config, self.database)

    def _pool(self) -> list[Article]:
        return self.database.pool(3, condition=FilmSection().wanted(self.config))

    def test_films_are_merged_across_cinemas(self) -> None:
        self.venues = {
            "Rio": [showing(1, "Film", performance(2, "https://rio/late"), performance(1, "https://rio/1", source="35mm"))],
            "Rex": [showing(1, "Film", performance(0.5, "https://rex/1")),
                    showing(2, "Mystery", performance(1), themoviedb=None),
                    showing(3, "Quiz", performance(1), category="quiz"),
                    showing(4, "Sold out", performance(1, sold_out=True)),
                    showing(5, "Over", performance(-1)),
                    showing(6, "Bad link", performance(1, "javascript:alert(1)"))],
        }
        self.assertEqual(self._update(), 1)
        film, = self._pool()
        self.assertEqual((film.url, film.title, film.source, film.section, film.length_label),
                         ("https://clusterflick.com/movies/1", "Film (1961)", "Ann Lee", "films", "1 h 30 min"))
        self.assertEqual(film.summary, "Directed by Ann Lee. With Bo Ek. Drama.")
        links = FilmSection().links(film)
        self.assertEqual([link.url for link in links], ["https://rex/1", "https://rio/1"])  # one per cinema, soonest first
        self.assertTrue(links[1].label.endswith(", Rio (35mm)"), links[1].label)
        self.assertFalse(any("pub" in url for url in self.requests))

    def test_unchanged_release_is_not_downloaded_again(self) -> None:
        self.venues = {"Rio": [showing(1, "Film", performance(1))]}
        self.assertEqual(self._update(), 1)
        self.requests.clear()
        self.assertEqual(self._update(), 0)
        self.assertEqual(self.requests, [cinema_listings.LATEST_URL])

    def test_stays_a_candidate_while_showing(self) -> None:
        self.venues = {"Rio": [showing(1, "Film", performance(1)), showing(2, "Other", performance(1))]}
        self._update()
        self.database.connection.execute("UPDATE articles SET published=0, fetched_at=0")
        self.assertEqual(self._pool(), [])
        self.release = "2"
        self.venues = {"Rio": [showing(1, "Film", performance(2))]}
        self.assertEqual(self._update(), 0)
        self.assertEqual([film.title for film in self._pool()], ["Film (1961)"])
        self.assertIsNone(self.database.connection.execute(
            "SELECT screenings FROM articles WHERE title LIKE 'Other%'").fetchone()[0])

    def test_unreadable_listings_are_tried_again(self) -> None:
        self.venues = {"Rio": [showing(1, "Film", performance(1))], "Rex": [showing(2, "Other", performance(1))]}
        self._update()
        self.release = "2"
        self.venues["Rex"] = None
        self._update()
        self.assertEqual(len(self._pool()), 2)  # Rex's film is kept
        self.assertEqual(self.database.get_state(cinema_listings.RELEASE_STATE), "1")

    def test_changed_format_does_not_raise(self) -> None:
        self.venues = {"Rio": [{"unexpected": 1}]}
        with self.assertLogs(cinema_listings.log, "WARNING"):
            self.assertEqual(self._update(), 0)

    def test_only_films_showing_soon_are_picked(self) -> None:
        self.venues = {"Rio": [showing(1, "Soon", performance(1)), showing(2, "Later", performance(9))]}
        self._update()
        self.assertEqual([pick.article.title for pick in ranker.select(self.config, self.database)], ["Soon (1961)"])
        self.config.settings(FilmSettings).film_days = 10
        self.assertEqual(len(self._pool()), 2)

    def test_off_by_default(self) -> None:
        self.assertEqual(FilmSection().fetch(Config(), self.database), 0)
        self.assertEqual(self.requests, [])

    def test_times_are_londons(self) -> None:
        self.assertEqual(cinema_listings.Screening(1782000000, "Rio", "https://rio/1").label,
                         "Sun 21 Jun 01:00, Rio")  # summer time


if __name__ == "__main__":
    unittest.main()
