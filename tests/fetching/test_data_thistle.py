import io
import json
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from typing import Any
from unittest import mock

from indefinite_articles.config import Config
from indefinite_articles.fetching import data_thistle
from indefinite_articles.mail.digest import Digest
from indefinite_articles.ranking.ranker import DigestPick
from indefinite_articles.sections.exhibition_section import ExhibitionSection, ExhibitionSettings
from indefinite_articles.sections.theatre_section import TheatreSection, TheatreSettings
from indefinite_articles.storage.article import Article
from indefinite_articles.storage.database import Database

HOUR = 3600


def event(name: str, *tags: str, venue: str = "Old Vic", days: float = 1, **changes: Any) -> dict:
    start = datetime.fromtimestamp(time.time() + days * 24 * HOUR, UTC).replace(hour=19, minute=30)
    return {"event_id": f"id-{name}-{venue}", "name": name, "status": "live", "website": "", "tags": list(tags),
            "descriptions": [{"type": "third-party", "description": "Theirs"}, {"type": "default", "description": "Ours"}],
            "schedules": [{"end_ts": "2027-04-01T00:00:00", "place": {"name": venue, "town": "London"},
                           "performances": [{"ts": start.isoformat(), "links": [{"url": "https://book/1"}]}]}],
            **changes}


class DataThistleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.database = Database(":memory:")
        self.addCleanup(self.database.close)
        self.config = Config(data_thistle_token="secret")
        self.config.settings(TheatreSettings).theatre_per_digest = 2
        self.config.settings(ExhibitionSettings).exhibitions_per_digest = 2
        self.events: dict[str, list[dict]] = {}  # by the first tag searched for
        self.requests: list[urllib.request.Request] = []
        self.error: Exception | None = None
        patch = mock.patch.object(urllib.request, "urlopen", self._open)
        patch.start()
        self.addCleanup(patch.stop)

    def _open(self, request: urllib.request.Request, timeout: float) -> io.BytesIO:
        self.requests.append(request)
        if self.error:
            raise self.error
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(request.full_url).query)
        events = self.events.get(query["tags"][0].split(",")[0], [])
        start = (int(query["page"][0]) - 1) * 20
        return io.BytesIO(json.dumps(events[start:start + 20]).encode())

    def _later(self, hours: float) -> None:
        """Make everything stored, and the time of the next refresh, `hours` older."""
        self.database.connection.execute("UPDATE articles SET published = published - ?", (hours * HOUR,))
        self.database.connection.execute("UPDATE state SET value = value - ?", (hours * HOUR,))

    def _shows(self) -> list[Article]:
        return self.database.pool(3, condition=f"section='theatre' AND {TheatreSection().wanted(self.config)}")

    def test_theatre(self) -> None:
        self.events["theatre"] = [event("Hamlet", "theatre"), event("Jokes", "theatre", "stand-up"),
                                  event("Off", "theatre", status="cancelled"), event("Over", "theatre", days=-2)]
        self.assertEqual(TheatreSection().fetch(self.config, self.database), 1)
        show, = self._shows()
        self.assertEqual((show.title, show.source, show.category, show.summary),
                         ("Hamlet", "Old Vic", "Theatre", "Until 1 April 2027. Ours"))
        self.assertEqual(show.url, "https://book/1#id-Hamlet-Old Vic")
        link, = TheatreSection().links(show)
        self.assertTrue(link.label.endswith(", Old Vic"), link.label)
        self.assertEqual(self.requests[0].get_header("Authorization"), "Bearer secret")

    def test_emphasis_is_removed(self) -> None:
        text = "_Sinatra_ is **the** show_of_the year, 2 * 3 * 4"
        self.events["theatre"] = [event("Sinatra", "theatre", descriptions=[{"type": "default", "description": text}])]
        TheatreSection().fetch(self.config, self.database)
        self.assertTrue(self._shows()[0].summary.endswith("Sinatra is the show_of_the year, 2 * 3 * 4"))

    def test_event_without_a_link_gets_a_search(self) -> None:
        hamlet = event("Hamlet", "theatre")
        hamlet["schedules"][0]["performances"][0]["links"] = [{"url": "javascript:alert(1)"}]
        self.events["theatre"] = [hamlet]
        TheatreSection().fetch(self.config, self.database)
        self.assertEqual(self._shows()[0].url, "https://www.google.com/search?q=Hamlet+Old+Vic#id-Hamlet-Old Vic")

    def test_every_page_is_read(self) -> None:
        self.events["theatre"] = [event(f"Show {number}", "theatre") for number in range(45)]
        self.assertEqual(TheatreSection().fetch(self.config, self.database), 45)
        self.assertEqual(len(self.requests), 3)

    def test_same_title_at_two_theatres(self) -> None:
        carol = event("A Christmas Carol", "theatre")
        self.events["theatre"] = [carol, {**carol, "event_id": "listed-twice"},
                                  event("A Christmas Carol", "theatre", venue="Rose")]
        TheatreSection().fetch(self.config, self.database)
        self.assertEqual(sorted(show.source for show in self._shows()), ["Old Vic", "Rose"])

    def test_exhibitions_tagged_only_visual_art_are_found(self) -> None:
        self.events = {"exhibition": [event("Birds", "exhibition"), event("Exhibition", "exhibition"),
                                      event("Guided", "exhibition", "tour"),
                                      event("Relaxed Hours: Birds", "exhibition")],
                       "!exhibition": [event("Bloomsbury", "visual art"), event("Pub quiz", "quiz")]}
        self.assertEqual(ExhibitionSection().fetch(self.config, self.database), 2)
        titles = [row["title"] for row in self.database.connection.execute("SELECT title FROM articles ORDER BY title")]
        self.assertEqual(titles, ["Birds", "Bloomsbury"])

    def test_refreshed_in_time_for_the_24_hour_limit(self) -> None:
        self.events["theatre"] = [event("Hamlet", "theatre"), event("Macbeth", "theatre"), event("Lear", "theatre")]
        TheatreSection().fetch(self.config, self.database)
        lear = next(show for show in self._shows() if show.title == "Lear")
        self.database.add_feedback(lear.id, 1, "")
        self._later(19)
        TheatreSection().fetch(self.config, self.database)
        self.assertEqual(len(self.requests), 1)
        self._later(2)
        self.events["theatre"] = [event("Hamlet", "theatre", website="https://new")]
        self.assertEqual(TheatreSection().fetch(self.config, self.database), 0)
        self.assertEqual([show.url for show in self._shows()], ["https://new#id-Hamlet-Old Vic"])
        stored = {row["title"]: row["summary"] for row in self.database.connection.execute("SELECT * FROM articles")}
        self.assertEqual(set(stored), {"Hamlet", "Lear"})  # Macbeth is gone; the rated one lost its text
        self.assertEqual(stored["Lear"], "")

    def test_failure(self) -> None:
        self.events["theatre"] = [event("Hamlet", "theatre")]
        TheatreSection().fetch(self.config, self.database)
        self._later(21)
        self.error = urllib.error.URLError("down")
        with self.assertLogs(data_thistle.log, "WARNING") as logs:
            self.assertEqual(TheatreSection().fetch(self.config, self.database), 0)
        self.assertNotIn("secret", "".join(logs.output))
        self.assertEqual(len(self._shows()), 1)
        TheatreSection().fetch(self.config, self.database)
        self.assertEqual(len(self.requests), 2)  # not tried again at once
        self._later(5)
        self.assertEqual(self._shows(), [])      # older than 24 hours
        self.error = None
        TheatreSection().fetch(self.config, self.database)
        self.assertEqual(len(self._shows()), 1)

    def test_changed_format_does_not_raise(self) -> None:
        self.events["theatre"] = [{"unexpected": 1}]
        with self.assertLogs(data_thistle.log, "WARNING"):
            self.assertEqual(TheatreSection().fetch(self.config, self.database), 0)

    def test_nothing_without_a_token(self) -> None:
        self.config.data_thistle_token = ""
        self.assertEqual(TheatreSection().fetch(self.config, self.database), 0)
        self.assertEqual(self.requests, [])

    def test_one_heading_and_the_credits_in_the_digest(self) -> None:
        picks = [DigestPick(Article(number, f"https://e/{number}", section.capitalize(), section=section), False)
                 for number, section in enumerate(("films", "theatre", "exhibitions"), start=1)]
        digest = Digest(picks)
        for body in (digest.text_body(), digest.html_body()):
            self.assertEqual(body.count("on in London"), 1)
            self.assertEqual(body.count("listings from Data Thistle"), 1)
            self.assertIn("https://www.datathistle.com/update/event-listing/", body)
            self.assertIn("Clusterflick (CC BY 4.0)", body)
        self.assertEqual(digest.html_body().count("<img"), 1)
        self.assertNotIn("Data Thistle", Digest(picks[:1]).text_body())


if __name__ == "__main__":
    unittest.main()
