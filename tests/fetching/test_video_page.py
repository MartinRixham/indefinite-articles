import unittest

from indefinite_articles.fetching.video_page import is_video_page, is_youtube_short


class IsVideoPageTests(unittest.TestCase):
    def test_video_pages(self) -> None:
        for url in ("https://www.youtube.com/watch?v=abc", "https://youtube.com/shorts/abc",
                    "https://m.youtube.com/live/abc", "https://youtu.be/abc", "https://vimeo.com/123456",
                    "https://tube.example/videos/watch/9c9de5e8-0a1e-484a-b099-e80766180a6d",
                    "https://tube.example/w/kkGMgK9ZtnKfYAgnEtQxbv"):
            with self.subTest(url):
                self.assertTrue(is_video_page(url))

    def test_other_pages(self) -> None:
        for url in ("https://www.youtube.com/@channel", "https://www.youtube.com/playlist?list=abc",
                    "https://youtu.be/", "https://vimeo.com/blog/post", "https://example.com/watch?v=abc",
                    "https://example.com/w/index.php", "https://[broken", ""):
            with self.subTest(url):
                self.assertFalse(is_video_page(url))


class IsYoutubeShortTests(unittest.TestCase):
    def test_only_shorts(self) -> None:
        self.assertTrue(is_youtube_short("https://www.youtube.com/shorts/abc"))
        for url in ("https://www.youtube.com/watch?v=abc", "https://example.com/shorts/abc", "https://[broken", ""):
            with self.subTest(url):
                self.assertFalse(is_youtube_short(url))


if __name__ == "__main__":
    unittest.main()
