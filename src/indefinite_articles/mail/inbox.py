"""Reading replies from an IMAP mailbox."""

import imaplib
import re
import ssl

from ..config import Config
from ..language_model.llm import LLM
from ..storage.database import Database
from .inbox_poll import InboxPoll, quote


def connect(config: Config) -> imaplib.IMAP4:
    server = config.email.imap
    context = ssl.create_default_context()
    if server.security == "ssl":
        connection = imaplib.IMAP4_SSL(server.host, server.port, ssl_context=context, timeout=60)
    else:
        connection = imaplib.IMAP4(server.host, server.port, timeout=60)
        if server.security == "starttls":
            connection.starttls(ssl_context=context)
    connection.login(server.username, server.password)
    return connection


# One line of a LIST response: (attributes) "delimiter" name.
LIST_RE = re.compile(r'\((?P<attributes>[^)]*)\) (?:"(?:[^"\\]|\\.)*"|NIL) (?P<name>.+)$')


def _spam_folder(connection: imaplib.IMAP4) -> str:
    """The folder the server marks as \\Junk (RFC 6154), or "" if there is none.

    Gmail marks its spam folder this way whatever its name: "[Gmail]/Spam",
    "[Google Mail]/Spam" or a translation.
    """
    imap_status, data = connection.list()
    if imap_status != "OK":
        return ""
    for line in data:
        if not isinstance(line, bytes):
            continue
        match = LIST_RE.match(line.decode("utf-8", "replace"))
        if match and "\\junk" in match["attributes"].lower().split():
            name = match["name"]
            if name.startswith('"') and name.endswith('"'):
                name = re.sub(r"\\(.)", r"\1", name[1:-1])
            return name
    return ""


def poll(config: Config, database: Database, llm: LLM | None) -> int:
    """Fetch unread replies from the inbox and the spam folder, record feedback.
    Returns number of replies used."""
    if not config.email.imap.host:
        return 0
    connection = connect(config)
    state = InboxPoll(config, database, llm, connection)
    try:
        imap_status, _ = connection.select(quote(config.email.imap_folder))
        if imap_status != "OK":
            raise RuntimeError(f"cannot select IMAP folder {config.email.imap_folder!r}")
        state.folder(config.email.imap_folder)
        # Replies a spam filter put in the spam folder are read like those in the inbox.
        spam = _spam_folder(connection)
        if spam and spam != config.email.imap_folder:
            imap_status, _ = connection.select(quote(spam))
            if imap_status == "OK":
                state.folder(spam)
    finally:
        try:
            connection.logout()
        except Exception:
            pass
    return state.used
