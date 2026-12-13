"""The sections of the digest: articles, podcast episodes, videos.

Each is a `section.Section`. The rest of the program only goes through `SECTIONS`, so a new
kind of section needs a class and an entry here.
"""

from .article_section import ArticleSection
from .podcast_section import PodcastSection
from .sections import Sections
from .video_section import VideoSection

# In digest order. An article with both audio and video is a podcast episode: it comes first.
SECTIONS = Sections(ArticleSection(), PodcastSection(), VideoSection())
