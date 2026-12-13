"""Recording the feedback in one reply, exactly once."""

import logging
import re
import time
from dataclasses import dataclass, field
from email.message import EmailMessage
from email.utils import parsedate_to_datetime

from ..config import Config
from ..language_model.errors import LLMUnavailable
from ..language_model.llm import LLM
from ..storage.database import Database
from . import replies
from .digest import TOKEN_PREFIX

log = logging.getLogger(__name__)

TOKEN_RE = re.compile(re.escape(TOKEN_PREFIX) + r"([0-9a-f]{8})")

# How long a reply waits for an unavailable LLM before only its structured ratings are
# used. Well inside the 14 days `InboxPoll` searches, so a reply can't drop out of the search.
LLM_WAIT_DAYS = 3


@dataclass
class ReplyResult:
    """What became of one reply ("ok", "ignored:sender", ...) and a line per item understood."""
    status: str
    summary: list[str] = field(default_factory=list)

    @property
    def ignored(self) -> bool:
        """Not a reply to a digest: leave the message untouched."""
        return self.status.startswith("ignored")


def _find_digest(database: Database, message: EmailMessage, text: str):
    match = TOKEN_RE.search(message.get("Subject", "") or "") or TOKEN_RE.search(text)
    refs = (message.get("In-Reply-To", "") or "").split() + (message.get("References", "") or "").split()
    return database.find_digest(match.group(1) if match else None, refs)


def _process_message(config: Config, database: Database, llm: LLM | None, message: EmailMessage) -> ReplyResult:
    """Stage feedback from one reply in the open transaction (not committed).

    Use handle_message(), which commits it together with the processed-message marker.
    """
    if not config.email.is_allowed_sender(message):
        return ReplyResult("ignored:sender")
    # Never treat our own digests/acknowledgements as replies (e.g. when to == from).
    if message.get("X-Indefinite-Articles-Digest") or message.get("X-Indefinite-Articles-Ack") or (
        (message.get("Auto-Submitted") or "no").lower() != "no"
    ):
        return ReplyResult("ignored:own")
    full = replies.body_text(message)
    digest = _find_digest(database, message, full)
    if digest is None:
        return ReplyResult("ignored:no-digest")
    items = database.digest_items(digest["id"])
    text = replies.strip_quoted(full)
    if not text:
        return ReplyResult("empty")
    interpretation = replies.understand(llm, text, items)

    summary = []
    for item_number in sorted(interpretation.ratings):
        rating = interpretation.ratings[item_number]
        article = items[item_number - 1]
        database.add_feedback(article.id, rating.rating, rating.comment)
        summary.append(f"{rating.label} #{item_number}: {article.title}"
                       + (f' — "{rating.comment}"' if rating.comment else ""))
    for comment in interpretation.general:
        database.add_general_comment(digest["id"], comment)
        summary.append(f'💬 general: "{comment}"')
    return ReplyResult("ok" if summary else "nothing-understood", summary)


def message_id(message: EmailMessage, fallback: str) -> str:
    return (message.get("Message-ID") or fallback).strip()


def handle_message(
    config: Config,
    database: Database,
    llm: LLM | None,
    message: EmailMessage,
    reply_id: str,
) -> ReplyResult:
    """Process a reply exactly once: its feedback and the processed marker are committed
    in one transaction, so a crash can never record one without the other."""
    if database.message_processed(reply_id):
        return ReplyResult("already-processed")
    try:
        result = _process_message(config, database, llm, message)
        database.mark_message(reply_id, commit=False)
        database.connection.commit()
    except BaseException:
        database.connection.rollback()
        raise
    return result


def _waited_too_long(message: EmailMessage) -> bool:
    """Whether the reply was sent more than LLM_WAIT_DAYS ago (or has no usable Date)."""
    try:
        sent = parsedate_to_datetime(message.get("Date", "") or "").timestamp()
    except (TypeError, ValueError):
        return True
    return time.time() - sent > LLM_WAIT_DAYS * 86400


def handle_when_possible(config: Config, database: Database, llm: LLM | None, message: EmailMessage,
                          reply_id: str) -> ReplyResult:
    """handle_message(). If the reply needs the LLM and it is unavailable, this raises
    LLMUnavailable and the reply is left unread and unprocessed for the next poll,
    until it has waited LLM_WAIT_DAYS; then it is handled without the LLM."""
    try:
        return handle_message(config, database, llm, message, reply_id)
    except LLMUnavailable as error:
        if not _waited_too_long(message):
            log.warning("reply %s left until the LLM is available: %s", reply_id, error)
            raise
        log.warning("reply %s waited %d days for the LLM (%s); using only its structured ratings",
                    reply_id, LLM_WAIT_DAYS, error)
        return handle_message(config, database, None, message, reply_id)
