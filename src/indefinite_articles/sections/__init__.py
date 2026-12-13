"""The sections of the digest: articles, podcast episodes, videos, foreign-language articles.

Each is a `section.Section`. The rest of the program only goes through `SECTIONS`, so a new
kind of section needs a class and an entry here.
"""

from .article_section import ArticleSection
from .foreign_section import ForeignSection
from .podcast_section import PodcastSection
from .sections import Sections
from .video_section import VideoSection

# In digest order. An article with both audio and video is a podcast episode: it comes first.
# Foreign-language articles come last, as they are what the media sections leave.
SECTIONS = Sections(ArticleSection(), PodcastSection(), VideoSection(), ForeignSection())
