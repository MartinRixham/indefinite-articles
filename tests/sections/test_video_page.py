import unittest

from indefinite_articles.sections.video_page import is_youtube_short


class IsYoutubeShortTests(unittest.TestCase):
    def test_only_shorts(self) -> None:
        self.assertTrue(is_youtube_short("https://www.youtube.com/shorts/abc"))
        for url in ("https://www.youtube.com/watch?v=abc", "https://example.com/shorts/abc", "https://[broken", ""):
            with self.subTest(url):
                self.assertFalse(is_youtube_short(url))


if __name__ == "__main__":
    unittest.main()
