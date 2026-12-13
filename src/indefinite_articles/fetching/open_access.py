"""Links to legally free copies of the papers picked for the digest, from OpenAlex.

OpenAlex (https://openalex.org) indexes the copies that publishers, preprint servers,
universities and funders make public themselves. A paper is looked up by its DOI, as the digest
is sent and for its few papers only, so OpenAlex learns only which papers you are sent, and a new paper has had as long as
possible to be indexed. It needs no account or key for this few requests.
"""

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable

from ..storage.article import Article
from ..storage.database import Database
from .feeds import USER_AGENT

log = logging.getLogger(__name__)

WORKS_URL = "https://api.openalex.org/works"
MAX_RESPONSE_BYTES = 1024 * 1024
TIMEOUT = 10
TIME_BUDGET = 30                # seconds of lookups before the digest goes out without the rest
REFUSALS = (401, 403, 429)      # HTTP statuses that the next request would get too


def _free_copy(doi: str) -> str:
    """The address of a free copy of the paper, or '' if OpenAlex knows of none."""
    address = f"{WORKS_URL}/doi:{urllib.parse.quote(doi, safe='/')}?select=best_oa_location"
    request = urllib.request.Request(address, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        answer = json.loads(response.read(MAX_RESPONSE_BYTES))
    location = answer.get("best_oa_location") if isinstance(answer, dict) else None
    if not isinstance(location, dict):
        return ""
    for key in ("landing_page_url", "pdf_url"):
        url = location.get(key)
        if isinstance(url, str) and url.startswith(("https://", "http://")):
            return url
    return ""


def add_links(database: Database, papers: Iterable[Article]) -> dict[int, str]:
    """Find free copies of the given papers (the digest's picks) that have a DOI and no link yet,
    store the links, and return them by article id.

    Gives up after `TIME_BUDGET` seconds, since the digest waits for it.
    """
    wanted = [article for article in papers if article.doi and not article.open_access_url]
    started = time.monotonic()
    found: dict[int, str] = {}
    for article in wanted:
        if time.monotonic() - started > TIME_BUDGET:
            log.warning("OpenAlex lookups took over %ds; sending the rest without links", TIME_BUDGET)
            break
        try:
            link = _free_copy(article.doi or "")
        except urllib.error.HTTPError as error:
            error.close()
            if error.code in REFUSALS:
                log.warning("OpenAlex refused a lookup (HTTP %d); sending without links", error.code)
                break
            log.debug("OpenAlex lookup of %s failed: HTTP %d", article.doi, error.code)  # 404: not indexed yet
            continue
        except (OSError, ValueError) as error:  # network trouble or a garbled answer
            log.debug("OpenAlex lookup of %s failed: %s", article.doi, error)
            continue
        if link:
            database.set_open_access_url(article.id, link)
            found[article.id] = link
    database.connection.commit()
    if wanted:
        log.info("free copies: found %d for %d papers", len(found), len(wanted))
    return found
