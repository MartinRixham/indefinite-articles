import json
import random
import threading
import time
import unittest
import urllib.error
from email.message import Message
from unittest import mock

from indefinite_articles.config import Config
from indefinite_articles.fetching import youtube
from indefinite_articles.fetching.entry import Entry
from indefinite_articles.fetching.youtube import VideoDetails
from indefinite_articles.language_model.llm import LLM
from indefinite_articles.ranking import ranker
from indefinite_articles.ranking.rating_queue import rating_queue
from indefinite_articles.sections.video_section import VideoSettings
from indefinite_articles.storage.database import Database

WATCH = "https://www.youtube.com/watch?v="


def video_page(seconds: int, live: bool = False) -> str:
    details = {"videoId": "abc", "lengthSeconds": str(seconds), "isLiveContent": live,
               "shortDescription": 'A tricky "lengthSeconds":"1" }; description'}
    return f'<script>var response = {{"videoDetails":{json.dumps(details)},"other":{{"lengthSeconds":"7"}}}};</script>'


class VideoDetailsTests(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertEqual(VideoDetails.parse(video_page(754)), VideoDetails(754.0, False))
        self.assertEqual(VideoDetails.parse(video_page(0, live=True)), VideoDetails(None, True))

    def test_pages_without_details(self) -> None:
        for page in ("", "<p>Before you continue</p>", '"videoDetails":{"videoId":"abc"}', '"videoDetails":{broken'):
            with self.subTest(page), self.assertRaises(ValueError):
                VideoDetails.parse(page)


class VideoFilterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config, self.database = Config(), Database(":memory:")
        self.addCleanup(self.database.close)
        self.settings = self.config.settings(VideoSettings)
        self.pages: dict[str, str | Exception] = {}
        self.requests: list[str] = []
        patch = mock.patch.object(youtube, "fetch", self._fetch)
        patch.start()
        self.addCleanup(patch.stop)

    def _fetch(self, url: str, timeout: int = 30) -> bytes:
        self.requests.append(url)
        page = self.pages[url]
        if isinstance(page, Exception):
            raise page
        return page.encode()

    def _add(self, name: str, page: str | Exception) -> None:
        self.pages[WATCH + name] = page
        # Each newer than the next, so they are shortlisted in the order they are added.
        self.database.add_article(Entry(WATCH + name, name, "", time.time() - len(self.pages)), name, section="videos")

    def _shortlisted(self) -> list[str]:
        ranker.look_up_details(self.config, self.database)
        return [article.title for article in ranker.shortlist(self.config, self.database)]

    def test_short_and_live_videos_left_out(self) -> None:
        self._add("short", video_page(599))
        self._add("enough", video_page(600))
        self._add("stream", video_page(7200, live=True))
        self._add("upcoming", video_page(0, live=True))
        self._add("unknown", "<p>Before you continue</p>")
        self.assertEqual(self._shortlisted(), ["enough", "unknown"])
        self.assertEqual({pick.article.title for pick in ranker.select(self.config, self.database, random.Random(1))},
                         {"enough", "unknown"})
        self.assertEqual({article.title for article in rating_queue(self.config, self.database)}, {"enough", "unknown"})
        self.requests.clear()
        self._shortlisted()
        self.assertEqual(self.requests, [WATCH + "unknown"])  # only what is still unknown is asked again

    def test_video_not_scored_until_its_details_are_found(self) -> None:
        self._add("film", "<p>Before you continue</p>")
        llm = mock.Mock(spec=LLM)
        llm.chat_json.return_value = {"score": 5}
        self._shortlisted()
        self.assertEqual(ranker.score_candidates(self.config, self.database, llm), 0)
        self.pages[WATCH + "film"] = video_page(1800)  # the next round's lookup works
        self._shortlisted()
        self.assertEqual(ranker.score_candidates(self.config, self.database, llm), 1)

    def test_others_take_the_places_of_those_left_out(self) -> None:
        self.settings.max_video_candidates = 2
        for index in range(5):
            self._add(f"short{index}", video_page(60))
        self._add("long1", video_page(1200))
        self._add("long2", video_page(1200))
        self.assertEqual(self._shortlisted(), ["long1", "long2"])

    def test_settings(self) -> None:
        self._add("short", video_page(60))
        self._add("stream", video_page(7200, live=True))
        self.settings.min_video_minutes = 0
        self.assertEqual(self._shortlisted(), ["short"])
        self.settings.min_video_minutes, self.settings.live_videos = 10, True
        self.assertEqual(self._shortlisted(), ["stream"])

    def test_nothing_looked_up_when_every_video_is_wanted(self) -> None:
        self.settings.min_video_minutes, self.settings.live_videos = 0, True
        self._add("short", video_page(60))
        self.assertEqual(self._shortlisted(), ["short"])
        self.assertEqual(self.requests, [])

    def test_length_from_the_feed(self) -> None:
        for name, seconds in (("brief", 300.0), ("film", 3000.0)):
            self.database.add_article(Entry(f"https://e/{name}", name, "", time.time(), duration=seconds,
                                            video_url=f"https://e/{name}.mp4"), "Feed", section="videos")
        self.database.add_article(Entry("https://e/pod", "pod", "", time.time(), duration=300.0,
                                        audio_url="https://e/pod.mp3"), "Pod", section="podcasts")
        self.assertEqual(self._shortlisted(), ["pod", "film"])  # the minimum is for videos only
        self.assertEqual(self.requests, [])

    def test_gives_up_when_refused_or_failing(self) -> None:
        refusal = urllib.error.HTTPError(WATCH, 429, "Too Many Requests", Message(), None)
        self.addCleanup(refusal.close)
        for error, expected in ((refusal, 1), (OSError("down"), youtube.MAX_FAILURES_IN_A_ROW)):
            for index in range(15):
                self._add(f"{type(error).__name__}{index}", error)
            self.pages = dict.fromkeys(self.pages, error)
            self.requests.clear()
            with self.subTest(error=error), self.assertLogs("indefinite_articles.fetching.youtube", "WARNING"):
                self._shortlisted()
            self.assertEqual(len(self.requests), expected)

    def test_stops_when_asked(self) -> None:
        self._add("film", video_page(1200))
        stop = threading.Event()
        stop.set()
        ranker.look_up_details(self.config, self.database, stop)
        self.assertEqual(self.requests, [])


if __name__ == "__main__":
    unittest.main()
