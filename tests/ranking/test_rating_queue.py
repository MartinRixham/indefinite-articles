import random
import unittest

from fake_llm import fake_embedding
from indefinite_articles.config import Config
from indefinite_articles.fetching.entry import Entry
from indefinite_articles.ranking.rating_queue import rating_queue, search_queue
from indefinite_articles.ranking.vectors import pack
from indefinite_articles.storage.database import Database


class RatingQueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config, self.database = Config(), Database(":memory:")
        self.addCleanup(self.database.close)

    def _article(self, title: str, source: str = "S", prefilter: float | None = None, category: str = "") -> int:
        self.database.add_article(Entry(f"https://e/{title}", title, "", None), source, category)
        article_id = self.database.connection.execute("SELECT id FROM articles WHERE title=?", (title,)).fetchone()[0]
        if prefilter is not None:
            self.database.set_prefilter({article_id: prefilter}, 1)
        self.database.connection.commit()
        return article_id

    def test_shows_each_article_in_the_pool_once(self) -> None:
        for index in range(8):
            self._article(f"A{index}", source=f"S{index % 3}", prefilter=index / 10)
        ids = [article.id for article in rating_queue(self.config, self.database, random.Random(1))]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {article.id for article in self.database.pool(3)})

    def test_ignores_the_prefilter(self) -> None:
        for index in range(10):
            self._article(f"A{index}", source=f"S{index}", prefilter=index / 10)
        orders = {tuple(article.id for article in rating_queue(self.config, self.database, random.Random(seed)))
                  for seed in range(5)}
        best_first = tuple(sorted((article.id for article in self.database.pool(3)),
                                  key=lambda article_id: -article_id))
        self.assertGreater(len(orders), 1)
        self.assertNotIn(best_first, orders)

    def test_chooses_the_feed_first(self) -> None:
        for index in range(20):
            self._article(f"busy {index}", source="Busy")
        quiet = self._article("quiet", source="Quiet")
        articles = list(rating_queue(self.config, self.database, random.Random(3)))
        self.assertIn(quiet, [article.id for article in articles[:4]])

    def test_categories_limit_the_pool(self) -> None:
        science = {self._article(f"science {index}", category="Science") for index in range(4)}
        self._article("politics", category="Politics")
        self._article("uncategorized")
        articles = list(rating_queue(self.config, self.database, random.Random(1), categories=["science"]))
        self.assertEqual({article.id for article in articles}, science)

    def _embedded(self, title: str, category: str = "") -> int:
        article_id = self._article(title, category=category)
        self.database.set_embedding(article_id, pack(fake_embedding(title)))
        self.database.connection.commit()
        return article_id

    def test_search_shows_the_closest_articles_first(self) -> None:
        rust = self._embedded("rust borrow checker explained")
        compiler = self._embedded("rust compiler release")
        self._embedded("gardening in winter")
        self._article("not embedded yet")
        query = pack(fake_embedding("rust borrow checker"))
        titles = [article.title for article in search_queue(self.config, self.database, query)]
        self.assertEqual(titles[:2], ["rust borrow checker explained", "rust compiler release"])
        self.assertEqual(len(titles), 3)
        self.assertEqual([article.id for article in search_queue(self.config, self.database, query)][:2],
                         [rust, compiler])

    def test_search_leaves_out_rated_articles_and_other_categories(self) -> None:
        rated = self._embedded("rust borrow checker")
        self.database.add_feedback(rated, 1, "")
        self._embedded("rust in science", category="Science")
        self._embedded("rust in politics", category="Politics")
        self.database.connection.commit()
        query = pack(fake_embedding("rust"))
        titles = [article.title for article in search_queue(self.config, self.database, query, ["science"])]
        self.assertEqual(titles, ["rust in science"])

    def test_search_ignores_vectors_of_another_size(self) -> None:
        self._embedded("rust")
        self.assertEqual(list(search_queue(self.config, self.database, pack([1.0, 0.0]))), [])
