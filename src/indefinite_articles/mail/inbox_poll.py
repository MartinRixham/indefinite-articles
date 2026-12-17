"""One poll of the mailbox: handling the unread replies in its folders."""

import email
import email.policy
import imaplib
import logging
from dataclasses import dataclass
from datetime import date, timedelta

from ..config import Config
from ..language_model.errors import LLMUnavailable
from ..language_model.llm import LLM
from ..language_model.wait_limits import WaitLimits
from ..storage.database import Database
from . import mailer
from .reply_handling import handle_when_possible, message_id

log = logging.getLogger(__name__)


def quote(folder: str) -> str:
    """An IMAP mailbox name as a quoted string, so names with spaces or brackets work."""
    return '"' + folder.replace("\\", "\\\\").replace('"', '\\"') + '"'


class _UnavailableChat:
    """The `ChatClient` used once the LLM has been unavailable during a poll: replies that
    need it then wait for the next poll without another slow attempt, and replies
    that don't are still handled."""

    @property
    def local_model(self) -> str:
        return ""

    def chat(self, system: str, user: str, json_mode: bool, purpose: str, thinking: bool) -> str:
        raise LLMUnavailable("the LLM was unavailable earlier in this poll")

    def update(self) -> None:
        pass


@dataclass
class InboxPoll:
    """State shared by the folders one poll reads."""
    config: Config
    database: Database
    llm: LLM | None
    connection: imaplib.IMAP4
    used: int = 0

    def folder(self, folder: str) -> None:
        """Handle the unread replies in one (already selected) folder."""
        config, connection = self.config, self.connection
        since = (date.today() - timedelta(days=14)).strftime("%d-%b-%Y")
        uids: list[str] = []
        for sender in config.email.allowed_senders:
            imap_status, data = connection.uid("SEARCH", "UNSEEN", "SINCE", since, "FROM", f'"{sender}"')
            if imap_status == "OK" and data and data[0]:
                uids += data[0].decode().split()
        uids = list(dict.fromkeys(uids))
        # Logged even when it is 0, so a quiet log can't mean the poll never ran.
        log.info("inbox poll: %d unread messages from allowed senders in %s", len(uids), folder)
        for uid in uids:
            imap_status, data = connection.uid("FETCH", uid, "(BODY.PEEK[])")
            if imap_status != "OK" or not data or not isinstance(data[0], tuple):
                continue
            message = email.message_from_bytes(data[0][1], policy=email.policy.default)
            # uids are per folder, so the fallback id names any folder but the main one.
            fallback = f"uid-{uid}" if folder == config.email.imap_folder else f"{folder}-uid-{uid}"
            reply_id = message_id(message, fallback)
            try:
                result = handle_when_possible(config, self.database, self.llm, message, reply_id)
            except LLMUnavailable:
                if self.llm is not None:
                    self.llm = LLM(self.llm.config, WaitLimits(), _UnavailableChat())
                continue
            except Exception:
                log.exception("failed to process message %s", reply_id)
                continue
            if result.status == "already-processed":
                continue
            log.info("reply %s: %s (%d items)", reply_id, result.status, len(result.summary))
            if result.ignored:
                continue
            self.used += 1
            connection.uid("STORE", uid, "+FLAGS", r"(\Seen)")
            if config.email.processed_folder:
                imap_status, _ = connection.uid("COPY", uid, quote(config.email.processed_folder))
                if imap_status == "OK":
                    connection.uid("STORE", uid, "+FLAGS", r"(\Deleted)")
                    connection.expunge()
            if config.email.send_acknowledgement:
                lines = result.summary or ["Sorry, I couldn't find any ratings in your reply. "
                                    "Try something like: +1 +3 -2"]
                try:
                    mailer.send(config, mailer.build_acknowledgement(config, message, lines))
                except Exception as error:
                    log.warning("could not send acknowledgement: %s", error)
