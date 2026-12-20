"""The sections of the digest: articles, podcast episodes, videos, foreign-language articles,
research papers, films showing in London.

Each is a `section.Section`. The rest of the program only goes through `SECTIONS`, so a new
kind of section needs a class and an entry here.
"""

from .article_section import ArticleSection
from .film_section import FilmSection
from .foreign_section import ForeignSection
from .journal_section import JournalSection
from .podcast_section import PodcastSection
from .sections import Sections
from .video_section import VideoSection

# In digest order. The feeds file says which section each feed's entries go in;
# films don't come from feeds.
SECTIONS = Sections(ArticleSection(), PodcastSection(), VideoSection(), ForeignSection(), JournalSection(),
                    FilmSection())
