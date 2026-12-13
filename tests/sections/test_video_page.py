import unittest

from indefinite_articles.sections.video_page import is_youtube_short, is_youtube_video


class IsYoutubeShortTests(unittest.TestCase):
    def test_only_shorts(self) -> None:
        self.assertTrue(is_youtube_short("https://www.youtube.com/shorts/abc"))
        for url in ("https://www.youtube.com/watch?v=abc", "https://example.com/shorts/abc", "https://[broken", ""):
            with self.subTest(url):
                self.assertFalse(is_youtube_short(url))

    def test_only_videos(self) -> None:
        self.assertTrue(is_youtube_video("https://www.youtube.com/watch?v=abc"))
        for url in ("https://www.youtube.com/shorts/abc", "https://example.com/watch?v=abc", "ftp://youtube.com/watch",
                    "https://[broken", ""):
            with self.subTest(url):
                self.assertFalse(is_youtube_video(url))


if __name__ == "__main__":
    unittest.main()
