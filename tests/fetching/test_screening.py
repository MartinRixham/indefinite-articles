import unittest
from datetime import UTC, datetime

from indefinite_articles.fetching.screening import Screening


class ScreeningTests(unittest.TestCase):
    def test_label(self) -> None:
        for start, expected in (
            (datetime(2026, 12, 26, 18, 30, tzinfo=UTC), "Sat 26 Dec 18:30, Rio"),
            (datetime(2027, 6, 8, 18, 30, tzinfo=UTC), "Tue 08 Jun 19:30, Rio"),  # summer time
            (datetime(2026, 12, 26, tzinfo=UTC), "Sat 26 Dec, Rio"),              # midnight: time unknown
            (datetime(2027, 6, 8, tzinfo=UTC), "Tue 08 Jun, Rio"),
            (datetime(2027, 6, 7, 23, tzinfo=UTC), "Tue 08 Jun, Rio"),
        ):
            with self.subTest(start=start):
                self.assertEqual(Screening(start.timestamp(), "Rio", "https://rio").label, expected)


if __name__ == "__main__":
    unittest.main()
