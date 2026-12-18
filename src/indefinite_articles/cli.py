"""Command line interface."""

import argparse
import email
import email.policy
import logging
import sqlite3
import sys
import textwrap
from collections.abc import Callable, Iterable, Sequence

from . import __version__
from .config import DEFAULT_CONFIG_PATH, Config, load as load_config
from .config_section import ConfigError
from .fetching import extract, feeds
from .fetching.parsed_feed import ParsedFeed
from .language_model.errors import LLMError
from .language_model.provider import chat_label, create_llm
from .mail import inbox, mailer, reply_handling
from .ranking import ranker
from .ranking.rating_queue import rating_queue, search_queue
from .ranking.vectors import pack
from .sections import SECTIONS
from .storage.article import Article
from .storage.database import Database, SourceStatistics


def _setup_logging(verbose: bool):
    # Under systemd, journald adds timestamps itself.
    import os
    log_format = "%(levelname)s %(name)s [%(threadName)s]: %(message)s"
    if not os.environ.get("JOURNAL_STREAM"):
        log_format = "%(asctime)s " + log_format
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format=log_format)


def _command_run(config: Config, args: argparse.Namespace):
    from .service import Service
    problems = config.problems()
    for problem in problems:
        logging.warning("config: %s", problem)
    if not config.feeds or not config.email.smtp.host:
        logging.error("cannot start: fix %s", args.config or DEFAULT_CONFIG_PATH)
        return 1
    llm = create_llm(config.llm, deadline=config.next_digest_time)
    if config.llm.pull_models:
        try:
            llm.pull_missing_models()
        except LLMError as error:
            logging.error("cannot start: %s", error)
            return 1  # systemd retries; Ollama resumes the download
    if config.llm.require_gpu and llm.chat_client.local_model:
        try:
            llm.ping()  # makes Ollama load the model
        except LLMError as error:
            logging.error("cannot start: %s", error)
            return 1  # systemd retries
        if llm.on_cpu_only():
            logging.error("cannot start: %s is running on the CPU (no compatible GPU);"
                          " set require_gpu = false in [llm] to allow this", llm.chat_client.local_model)
            return 78  # RestartPreventExitStatus in the unit file
    Service(config).run()
    return 0


def _command_fetch(config: Config, args: argparse.Namespace):
    from .daemon import prefilter, refresh
    with Database(config.database) as database:
        llm = create_llm(config.llm)
        if args.no_score:
            print(f"{feeds.update_all(config, database)} new articles")
            try:
                prefilter(config, database, llm)
            except LLMError as error:
                logging.warning("%s", error)
        else:
            print(f"{refresh(config, database, llm)} new articles")
        return 0


def _command_feeds(config: Config, args: argparse.Namespace):
    """List configured feeds with their health."""
    import time
    with Database(config.database) as database:
        states = database.feed_states()
        counts = database.articles_per_source(7)
        statistics = database.source_statistics()
        if args.categories:
            categories: dict[str, int] = {}
            for feed in config.feeds:
                categories[feed.category or "(none)"] = categories.get(feed.category or "(none)", 0) + 1
            for category, count in sorted(categories.items()):
                print(f"{count:4}  {category}")
            print(f"{len(config.feeds):4}  total")
            return 0
        now = time.time()
        shown = 0
        for feed in sorted(config.feeds, key=lambda feed: (feed.category, feed.name or feed.url)):
            state = states.get(feed.url)
            source = feed.source(state["title"] if state else "")
            if state is None:
                health = "never fetched"
            elif state["failures"]:
                health = f"FAILING x{state['failures']}: {state['last_error'][:60]}"
            else:
                health = f"ok {int((now - state['last_success']) / 60)}m ago"
            if args.broken and (state is None or not state["failures"]):
                continue
            votes = statistics.get(source, SourceStatistics())
            print(f"{feed.category[:18]:18}  {source[:34]:34}  {counts.get(source, 0):4}/wk  "
                  f"+{votes.likes}/-{votes.dislikes}  {health}")
            if args.broken:
                print(f"{'':18}  {feed.url}")
            shown += 1
        print(f"-- {shown} feeds shown, {len(config.feeds)} configured")
        return 0


def _command_digest(config: Config, args: argparse.Namespace):
    from .daemon import send_digest
    with Database(config.database) as database:
        message = send_digest(config, database, dry_run=args.dry_run)
        if message is None:
            print("no candidate articles; run `indefinite-articles fetch` first", file=sys.stderr)
            return 1
        if args.dry_run:
            print(mailer.part_text(message))
        else:
            print(f"sent: {message['Subject']}")
        return 0


def _command_poll(config: Config, args: argparse.Namespace):
    with Database(config.database) as database:
        llm = create_llm(config.llm)
        print(f"processed {inbox.poll(config, database, llm)} replies")
        if ranker.update_profile(config, database, llm):
            print("profile updated")
        return 0


def _command_feedback(config: Config, args: argparse.Namespace):
    """Process a reply saved as an .eml file (or stdin) without IMAP."""
    with Database(config.database) as database:
        llm = create_llm(config.llm)
        raw = open(args.file, "rb").read() if args.file != "-" else sys.stdin.buffer.read()
        message = email.message_from_bytes(raw, policy=email.policy.default)
        import hashlib
        # Same exactly-once bookkeeping as IMAP polling, so a later poll won't count it again.
        reply_id = reply_handling.message_id(message, "file-" + hashlib.sha256(raw).hexdigest()[:16])
        result = reply_handling.handle_message(config, database, llm, message, reply_id)
        print(result.status)
        for line in result.summary:
            print(" ", line)
        if ranker.update_profile(config, database, llm):
            print("profile updated")
        return 0 if result.status == "ok" else 1


RATE_HELP = ("Rate each article: + like, - dislike (add a comment after either, e.g. "
             "\"+ more like this\"), r to read the full text, Enter to skip, q to stop.")
READ_CHARACTERS = 200_000  # of an article's text shown by r; the LLM gets only article_chars


def _age_label(timestamp: float | None) -> str:
    """How long ago `timestamp` was, e.g. "40 min ago", "5 h ago" or "2 days ago"."""
    import time
    if not timestamp:
        return ""
    minutes = max(0, int((time.time() - timestamp) / 60))
    if minutes < 120:
        return f"{minutes} min ago"
    hours = minutes // 60
    return f"{hours} h ago" if hours < 48 else f"{hours // 24} days ago"


def _full_text(config: Config, article: Article) -> str:
    """The article's text for reading: what extraction already stored if it got the whole
    page, else downloaded now. Something with no page to read, such as a video, gives the feed's
    description. Raises OSError, ValueError or `extract.BlockedAddress`."""
    if article.content_status == "ok" and article.content and len(article.content) < config.article_chars:
        return article.content  # stored text is cut to article_chars, so this is all of it
    if not SECTIONS.section_of(article).has_page(article):
        return f"(There is no web page to read. The feed's description:)\n{article.summary}" if article.summary else ""
    return extract.fetch_page(article.url, READ_CHARACTERS, config.allow_private_addresses)


def _show_full_text(config: Config, article: Article) -> None:
    """Show the article's full text in a pager, or say why it couldn't be loaded."""
    import pydoc
    print("Loading the article…")
    try:
        body = _full_text(config, article)
    except (OSError, ValueError, extract.BlockedAddress) as error:
        print(f"Couldn't load the article: {error}")
        return
    if not body.strip():
        print("No article text found.")
        return
    paragraphs = [textwrap.fill(line, width=100) for line in body.splitlines() if line.strip()]
    text = f"{article.title}\n{article.url}\n\n" + "\n\n".join(paragraphs) + "\n"
    if _use_less():
        pydoc.pipe_pager(text, "less", article.title)
    else:
        pydoc.pager(text, article.title)


def _use_less() -> bool:
    """Whether to page with less ourselves. pydoc.pager would fall back to more, which can't
    scroll back: it looks for less by running `(less)`, which on a terminal fails with
    "Missing filename". A $MANPAGER or $PAGER, or output that isn't a terminal, is left to pydoc."""
    import os
    import shutil
    if os.environ.get("MANPAGER") or os.environ.get("PAGER") or os.environ.get("TERM") in ("dumb", "emacs"):
        return False
    return sys.stdin.isatty() and sys.stdout.isatty() and shutil.which("less") is not None


def _rate_session(database: Database, articles: Iterable[Article], read_line: Callable[[str], str],
                  count: int, read_article: Callable[[Article], None]) -> tuple[int, int]:
    """Show `articles` one by one and record the reader's ratings; returns (likes, dislikes).

    r calls `read_article` and asks again. Stops after `count` articles (0: no limit), at q
    or at the end of input. Each rating is committed at once, so stopping (or Ctrl-C) loses
    nothing.
    """
    print(RATE_HELP)
    likes = dislikes = 0
    for number, article in enumerate(articles, start=1):
        details = " · ".join(part for part in (article.source_label, _age_label(article.published or article.fetched_at),
                                               article.length_label) if part)
        print(f"\n── {number} " + "─" * 50)
        print(article.title)
        print(details)
        blurb = article.blurb(600)
        if blurb:
            print(textwrap.fill(blurb, width=100))
        print(article.url)
        while True:
            try:
                answer = read_line("> ").strip()
            except EOFError:
                answer = "q"
            if answer in ("", "+", "-", "q") or answer[0] in "+-":
                break
            if answer == "r":
                read_article(article)
            else:
                print(RATE_HELP)
        if answer == "q":
            break
        if answer:
            rating = 1 if answer[0] == "+" else -1
            database.add_feedback(article.id, rating, answer[1:].strip()[:500])
            database.connection.commit()
            likes, dislikes = likes + (rating > 0), dislikes + (rating < 0)
        if count and number >= count:
            break
    else:
        print("\nNo more articles to rate.")
    return likes, dislikes


def _command_rate(config: Config, args: argparse.Namespace):
    """Rate articles at the terminal, beyond those the digest shows."""
    if args.category:
        known = sorted({feed.category for feed in config.feeds if feed.category}, key=str.lower)
        unknown = [category for category in args.category
                   if category.lower() not in {name.lower() for name in known}]
        if unknown:
            print(f"Unknown categor{'ies' if len(unknown) > 1 else 'y'}: {', '.join(unknown)}."
                  f" Known categories: {', '.join(known) or '(none)'}.", file=sys.stderr)
            return 2
    query = None
    if args.search:
        if not config.llm.embedding_model:
            print("--search needs an embedding_model in the config.", file=sys.stderr)
            return 2
        try:
            query = pack(create_llm(config.llm).embed([args.search], purpose="search")[0])
        except LLMError as error:
            print(f"Couldn't embed the search text: {error}", file=sys.stderr)
            return 1
    with Database(config.database) as database:
        categories = args.category or ()
        articles = (rating_queue(config, database, categories=categories) if query is None
                    else search_queue(config, database, query, categories))
        likes, dislikes = _rate_session(database, articles, input, args.count,
                                         lambda article: _show_full_text(config, article))
        print(f"\n{likes} like{'s' * (likes != 1)} and {dislikes} dislike{'s' * (dislikes != 1)} recorded.")
        if likes or dislikes:
            print("The service learns from them at its next inbox poll"
                  f" (every {config.poll_interval_minutes} minutes).")
        return 0


def _edit_text(text: str) -> str | None:
    """`text` as the reader leaves it after editing it in $VISUAL or $EDITOR (default vi),
    or None if the editor couldn't be run or exited with an error."""
    import os
    import shlex
    import subprocess
    import tempfile
    editor = shlex.split(os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi")
    with tempfile.TemporaryDirectory(prefix="indefinite-articles-") as directory:
        path = os.path.join(directory, "profile.txt")
        with open(path, "w", encoding="utf-8") as file:
            file.write(text.rstrip("\n") + "\n")
        try:
            result = subprocess.run([*editor, path])
        except OSError as error:
            print(f"Couldn't run the editor {editor[0]!r}: {error}", file=sys.stderr)
            return None
        if result.returncode:
            print(f"The editor exited with code {result.returncode}.", file=sys.stderr)
            return None
        with open(path, encoding="utf-8") as file:
            return file.read()


def _replace_profile(database: Database, profile: sqlite3.Row, text: str) -> None:
    """Store `text` as the new profile in place of `profile`, the current one."""
    from .language_model.assistant import MAX_PROFILE_CHARS
    pending = database.feedback_since(profile["created_at"])
    database.add_profile(text, note="set manually")
    print("profile replaced")
    if len(text) > MAX_PROFILE_CHARS:
        print(f"Warning: the profile is {len(text)} characters; the next automatic update"
              f" keeps only the last {MAX_PROFILE_CHARS}.")
    if pending.feedback or pending.comments:
        counts = [f"{count} {noun}{'s' * (count != 1)}" for count, noun in
                  ((len(pending.feedback), "rating"), (len(pending.comments), "comment")) if count]
        print(f"Note: the {' and '.join(counts)} received since the last profile update"
              " won't be worked into it.")


def _command_profile(config: Config, args: argparse.Namespace):
    with Database(config.database) as database:
        if args.set:
            _replace_profile(database, ranker.ensure_profile(config, database), args.set)
            return 0
        if args.edit:
            profile = ranker.ensure_profile(config, database)
            current = profile["text"]
            edited = _edit_text(current)
            if edited is None:
                return 1
            edited = edited.strip()
            if not edited:
                print("empty profile; nothing changed")
                return 1
            if edited == current.strip():
                print("profile unchanged")
                return 0
            _replace_profile(database, profile, edited)
            return 0
        if args.history:
            for row in database.connection.execute("SELECT * FROM profiles ORDER BY id"):
                print(f"--- version {row['id']} ({row['note']})")
                print(row["text"], "\n")
            return 0
        row = ranker.ensure_profile(config, database)
        print(row["text"])
        return 0


def _command_extract(config: Config, args: argparse.Namespace):
    """Show what the LLM would see for a URL."""
    print(extract.fetch_page(args.url, config.article_chars, config.allow_private_addresses))
    return 0


def _command_status(config: Config, args: argparse.Namespace):
    with Database(config.database) as database:
        for key, value in database.statistics().items():
            print(f"{key:18} {value}")
            if key == "embedded" and config.llm.embedding_model:
                print(f"{'unembedded':18} {database.count_unembedded(config.max_article_age_days)}")
        failing = database.count_failing_feeds({feed.url for feed in config.feeds})
        print(f"{'feeds_failing':18} {failing}")
        for plural, count in SECTIONS.counts(database).items():
            print(f"{plural.replace(' ', '_'):18} {count}")
        print(f"{'last_digest':18} {database.get_state('last_digest_date', 'never')}")
        return 0


def _command_volume(config: Config, args: argparse.Namespace):
    """Show the average number of new articles to embed that are fetched in each hour of the day."""
    with Database(config.database) as database:
        volume = database.hourly_volume(config.max_article_age_days)
    if not volume.days:
        print("less than a day of feed history; try again later", file=sys.stderr)
        return 1
    busiest = max(volume.averages)
    for hour, average in enumerate(volume.averages):
        bar = "#" * round(40 * average / busiest) if busiest else ""
        print(f"{hour:02}:00  {average:7.1f}  {bar}".rstrip())
    print(f"-- {sum(volume.averages):.1f} new articles to embed a day, averaged over {volume.days}"
          f" {'day' if volume.days == 1 else 'days'} (local time)")
    return 0


def _command_check(config: Config, args: argparse.Namespace):
    ok = True
    for problem in config.problems():
        print(f"[warn] config: {problem}")
    try:
        print(f"[ok]   LLM {chat_label(config.llm)}: {create_llm(config.llm).ping().strip()[:40]!r}")
    except LLMError as error:
        ok = False
        print(f"[FAIL] LLM: {error}")
    if config.llm.embedding_model:
        try:
            dimension = len(create_llm(config.llm).embed(["test"])[0])
            print(f"[ok]   embeddings {config.llm.embedding_model}: {dimension} dimensions")
        except LLMError as error:
            print(f"[warn] embeddings {config.llm.embedding_model}: {error}\n"
                  f"       (without it only the newest articles are considered; "
                  f"try: ollama pull {config.llm.embedding_model})")
    print(f"[info] {len(config.feeds)} feeds configured")
    for feed in config.feeds[: args.feeds]:
        try:
            parsed = ParsedFeed.parse(feeds.fetch(feed.url))
            print(f"[ok]   feed {feed.source(parsed.title)}: {len(parsed.entries)} entries")
        except Exception as error:
            ok = False
            print(f"[FAIL] feed {feed.url}: {error}")
    if config.email.imap.host:
        try:
            connection = inbox.connect(config)
            status, _ = connection.select(config.email.imap_folder, readonly=True)
            connection.logout()
            print(f"[{'ok' if status == 'OK' else 'FAIL'}]   IMAP {config.email.imap.host}"
                  f" folder {config.email.imap_folder}")
            ok &= status == "OK"
        except Exception as error:
            ok = False
            print(f"[FAIL] IMAP: {error}")
    if args.send_test:
        from email.message import EmailMessage
        test_message = EmailMessage()
        test_message["Subject"] = "indefinite-articles: test email"
        test_message["From"], test_message["To"] = config.email.sender, config.email.to
        test_message.set_content("If you can read this, SMTP is configured correctly.")
        try:
            mailer.send(config, test_message)
            print(f"[ok]   SMTP test email sent to {config.email.to}")
        except Exception as error:
            ok = False
            print(f"[FAIL] SMTP: {error}")
    return 0 if ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    arg_parser = argparse.ArgumentParser(
        prog="indefinite-articles",
        description="Daily article recommendations by email, trained on your replies with a local LLM.",
    )
    arg_parser.add_argument("-c", "--config", help=f"config file (default {DEFAULT_CONFIG_PATH})")
    arg_parser.add_argument("-v", "--verbose", action="store_true")
    arg_parser.add_argument("--version", action="version", version=f"indefinite-articles {__version__}")
    subparsers = arg_parser.add_subparsers(dest="cmd", required=True)

    subparsers.add_parser("run", help="run the service (used by systemd)").set_defaults(handler=_command_run)
    parser = subparsers.add_parser("feeds", help="list feeds and their health")
    parser.add_argument("--broken", action="store_true", help="only failing feeds")
    parser.add_argument("--categories", action="store_true", help="count feeds per category")
    parser.set_defaults(handler=_command_feeds)
    parser = subparsers.add_parser("fetch", help="fetch feeds now and score new articles")
    parser.add_argument("--no-score", action="store_true")
    parser.set_defaults(handler=_command_fetch)
    parser = subparsers.add_parser("digest", help="build and send a digest now")
    parser.add_argument("-n", "--dry-run", action="store_true", help="print instead of sending")
    parser.set_defaults(handler=_command_digest)
    subparsers.add_parser("poll", help="read replies from IMAP now").set_defaults(handler=_command_poll)
    parser = subparsers.add_parser("feedback", help="process a reply from an .eml file (- for stdin)")
    parser.add_argument("file")
    parser.set_defaults(handler=_command_feedback)
    parser = subparsers.add_parser("rate", help="rate articles at the terminal, beyond those the digest shows")
    parser.add_argument("-n", "--count", type=int, default=0, metavar="N", help="stop after N articles")
    parser.add_argument("--category", action="append", metavar="NAME",
                        help="only articles from feeds in this category (repeatable; see feeds --categories)")
    parser.add_argument("-s", "--search", metavar="TEXT",
                        help="show the articles closest in meaning to TEXT first, instead of a random order")
    parser.set_defaults(handler=_command_rate)
    parser = subparsers.add_parser("profile", help="show, edit or replace the reader profile")
    parser.add_argument("--history", action="store_true")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--set", metavar="TEXT", help="replace the profile")
    actions.add_argument("--edit", action="store_true", help="edit the profile in $VISUAL or $EDITOR")
    parser.set_defaults(handler=_command_profile)
    subparsers.add_parser("status", help="show database statistics").set_defaults(handler=_command_status)
    subparsers.add_parser("volume", help="show the average number of new articles to embed per hour of the day"
                          ).set_defaults(handler=_command_volume)
    parser = subparsers.add_parser("extract", help="show the article text extracted from a URL")
    parser.add_argument("url")
    parser.set_defaults(handler=_command_extract)
    parser = subparsers.add_parser("check", help="test LLM, feeds, IMAP and (optionally) SMTP")
    parser.add_argument("--send-test", action="store_true", help="also send a test email")
    parser.add_argument("--feeds", type=int, default=3, help="number of feeds to test")
    parser.set_defaults(handler=_command_check)

    args = arg_parser.parse_args(argv)
    _setup_logging(args.verbose)
    try:
        config = load_config(args.config)
    except (ConfigError, OSError) as error:
        print(f"indefinite-articles: {error}", file=sys.stderr)
        return 2
    try:
        return args.handler(config, args)
    except KeyboardInterrupt:
        return 130
