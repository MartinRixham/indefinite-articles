"""Tell feeds that publish audio or video episodes from article feeds that attach media to posts."""

import re
from collections.abc import Sequence

EPISODE_FEED_SHARE = 0.8  # of a feed's entries with audio (or video), for them to count as episodes
# Namespaces only podcast feeds declare: iTunes, Podcasting 2.0 and Google Play.
PODCAST_NAMESPACES = re.compile(rb"itunes\.com/dtds/podcast|podcastindex\.org/namespace|google\.com/schemas/play-podcasts",
                                re.I)


def publishes_episodes(feed_data: bytes, media_urls: Sequence[str]) -> bool:
    """Whether a feed's media are its main content, not attachments: it declares a podcast
    namespace (as video podcasts do too) and most of its entries have media.

    `media_urls` has one item per entry: its audio (or video) enclosure, or ''.
    """
    return (sum(map(bool, media_urls)) >= EPISODE_FEED_SHARE * max(1, len(media_urls))
            and bool(PODCAST_NAMESPACES.search(feed_data)))
