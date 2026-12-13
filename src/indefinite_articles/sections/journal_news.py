"""Recognise the items in journals' feeds that aren't papers: news, editorials, letters, corrections."""

import re

from ..fetching.entry import Entry

# What publishers call such items in `dc:type` or `prism:section`, in lower case. "Perspective" and
# "opinion" are not here: in most journals those are scholarly reviews (but see `SCIENCE_PERSPECTIVE`).
NEWS_KINDS = frozenset((
    # Science and its sister journals
    "books et al.", "editors' choice", "expert voices", "feature", "focus", "in depth", "letter", "news",
    "policy forum", "research highlights", "working life",
    # The Lancet and its sister journals
    "clinical picture", "clinical rounds", "comment", "correspondence", "department of error", "essay",
    "lecture", "newsdesk", "obituary", "perspectives", "world report",
    # Cell Press
    "commentary", "letter response", "matter of opinion", "preview", "spotlight",
    # Wiley and the American Physical Society
    "back cover", "cover", "cover picture", "editorials, essays, and announcements", "frontispiece",
    "inside back cover", "inside front cover", "introducing…", "issue information", "letter to the editor",
    # Several
    "correction", "corrections", "editorial", "errata", "erratum", "retraction",
))

# Publishers that label nothing but tell them apart in the DOI: Nature's magazine part, PNAS's "In This
# Issue", and NEJM's correspondence, editorials, images and perspectives.
NEWS_DOI = re.compile(r"10\.1038/d\d|10\.1073/iti|10\.1056/nejm(?:c|e|icm|p)\d", re.I)

# In Science itself, a perspective is a short commentary on another paper.
SCIENCE_PERSPECTIVE = ("10.1126/science.", "perspective")

CORRECTION_TITLE = re.compile(r"(?:(?:author|publisher) )?correction(?: to)?:|correction to |errat(?:um|a)\b|"
                              r"retraction(?: note)?:", re.I)


def is_journal_news(entry: Entry) -> bool:
    """Whether `entry` is from a journal (it has a DOI) but isn't a paper."""
    kinds = {kind.strip().lower().replace("’", "'") for kind in entry.kinds}
    doi_prefix, perspective = SCIENCE_PERSPECTIVE
    return bool(entry.doi) and (
        not kinds.isdisjoint(NEWS_KINDS)
        or (perspective in kinds and entry.doi.lower().startswith(doi_prefix))
        or NEWS_DOI.match(entry.doi) is not None
        or CORRECTION_TITLE.match(entry.title) is not None)
