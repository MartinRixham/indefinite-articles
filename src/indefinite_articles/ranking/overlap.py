"""How much articles resemble each other, from their embeddings."""

from collections import Counter
from collections.abc import Iterable

import numpy as np

from ..storage.article import Article
from .vectors import unpack


class Overlap:
    """How much candidates overlap in subject, from their embeddings.

    Embeddings of news articles all point in roughly the same direction, so the cosine
    similarity is taken after subtracting the mean vector of the candidates given
    (articles, podcast episodes and videos each get their own): unrelated articles then come
    out near 0, and two reports of the same story near 1.
    """

    def __init__(self, vectors: dict[int, bytes]):
        # Ignore vectors from a different model (e.g. after changing embedding_model).
        dimension = Counter(len(vector) for vector in vectors.values()).most_common(1)
        ids = [article_id for article_id, vector in vectors.items() if dimension and len(vector) == dimension[0][0]]
        self._rows = {article_id: row for row, article_id in enumerate(ids)}
        if len(ids) < 2:
            self._matrix = np.zeros((len(ids), 1), dtype=np.float32)
            return
        matrix = unpack([vectors[article_id] for article_id in ids])
        matrix = matrix - matrix.mean(axis=0)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        self._matrix = matrix / np.where(norms > 0, norms, 1.0)

    def closest(self, article: Article, others: Iterable[Article]) -> float:
        """The similarity of `article` to the most similar of `others`, 0..1 (0 if there are
        none, or no embedding to compare)."""
        return max(0.0, self.nearest(article, others) or 0.0)

    def nearest(self, article: Article, others: Iterable[Article]) -> float | None:
        """The cosine similarity, -1..1, of `article` to the most similar of `others`; -1 if
        none of them has an embedding, None if `article` has none."""
        row = self._rows.get(article.id)
        if row is None:
            return None
        other_rows = [self._rows[other.id] for other in others if other.id in self._rows]
        if not other_rows:
            return -1.0
        return float((self._matrix[other_rows] @ self._matrix[row]).max())
