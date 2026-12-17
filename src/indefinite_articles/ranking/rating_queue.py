"""Articles to show the reader for rating at the terminal (`indefinite-articles rate`).

The digest only shows what already matches the profile, so the reader can't tell it about
anything else they would like. The rating queue therefore ignores the profile and the
classifier: it picks a random feed, then a random article from it, so busy feeds don't
dominate and every subject the feeds cover gets a look in.

With a search text (`rate --search`), `search_queue` shows the articles whose embeddings
are closest to the text's instead, so the reader can rate a subject they have in mind.
"""

import random
from collections.abc import Collection, Iterator

import numpy as np

from ..config import Config
from ..sections import SECTIONS
from ..storage.article import Article
from ..storage.database import Database
from .vectors import unpack


def _unrated(config: Config, database: Database, categories: Collection[str]) -> list[Article]:
    """Unsent, unrated recent articles, only from feeds in `categories` (ignoring case) if any."""
    wanted = {category.lower() for category in categories}
    return [article for article in database.pool(config.max_article_age_days, condition=SECTIONS.wanted(config))
            if not wanted or article.category.lower() in wanted]


def rating_queue(config: Config, database: Database, randomizer: random.Random | None = None,
                 categories: Collection[str] = ()) -> Iterator[Article]:
    """Unsent, unrated recent articles in random order, each once: a random feed first,
    then a random article from it.

    With `categories`, only articles from feeds in one of those categories (ignoring case)."""
    randomizer = randomizer or random.Random()
    by_source: dict[str, list[Article]] = {}
    for article in _unrated(config, database, categories):
        by_source.setdefault(article.source, []).append(article)
    for articles in by_source.values():
        randomizer.shuffle(articles)
    while by_source:
        source = randomizer.choice(sorted(by_source))
        yield by_source[source].pop()
        if not by_source[source]:
            del by_source[source]


def search_queue(config: Config, database: Database, query: bytes,
                 categories: Collection[str] = ()) -> Iterator[Article]:
    """The articles `rating_queue` would show, most similar to the packed vector `query` first.

    Articles without an embedding yet (or one from another model) are left out."""
    articles = _unrated(config, database, categories)
    vectors = database.vectors_of(article.id for article in articles)
    embedded = [article for article in articles if len(vectors.get(article.id, b"")) == len(query)]
    if not embedded:
        return
    similarities = unpack([vectors[article.id] for article in embedded]) @ unpack([query])[0]
    for index in np.argsort(-similarities, kind="stable"):
        yield embedded[index]
