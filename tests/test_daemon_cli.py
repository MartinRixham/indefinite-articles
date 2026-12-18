import contextlib
import io
import shutil
import tempfile
import unittest
from email.message import EmailMessage
from pathlib import Path
from unittest import mock

from fake_llm import fake_embedding
from indefinite_articles import cli, daemon
from indefinite_articles.config import Config
from indefinite_articles.fetching import apple_podcasts, extract, feeds
from indefinite_articles.fetching.entry import Entry
from indefinite_articles.fetching.extract import ArticleContent
from indefinite_articles.fetching.feed import Feed
from indefinite_articles.language_model.errors import LLMError, LLMUnavailable
from indefinite_articles.language_model.llm import LLM
from indefinite_articles.language_model.provider import create_llm
from indefinite_articles.mail import mailer
from indefinite_articles.ranking import embed, ranker
from indefinite_articles.ranking.vectors import pack
from indefinite_articles.sections.article_section import ArticleSettings
from indefinite_articles.sections.podcast_section import PodcastSettings
from indefinite_articles.service import Service
from indefinite_articles.storage.article import Article
from indefinite_articles.storage.database import Database


def config_with_articles(count: int = 3) -> tuple[Config, Database]:
    config = Config()
    config.email.sender, config.email.to = "bot@example.org", "you@example.com"
    config.fetch_full_articles = False
    config.settings(ArticleSettings).articles_per_digest = 2
    config.settings(ArticleSettings).exploration = 0
    database = Database(":memory:")
    for index in range(count):
        database.add_article(Entry(f"https://e/{index}", f"Article {index}", "", None), f"S{index}")
    database.connection.commit()
    return config, database


class DaemonFunctionTests(unittest.TestCase):
    def setUp(self):
        self.config, self.database = config_with_articles()
        self.addCleanup(self.database.close)
        self.llm = mock.Mock(spec=LLM)

    def test_prefilter_skipped_without_embedding_model(self):
        self.config.llm.embedding_model = ""
        with mock.patch.object(embed, "embed_new", side_effect=AssertionError("embedded")):
            daemon.prefilter(self.config, self.database, self.llm)

    def test_failed_embedding_stops_the_round_before_scoring(self):
        for error in (LLMError("HTTP 500"), LLMUnavailable("stopped responding")):
            self.llm.embed.side_effect = error
            with self.subTest(error=error), \
                 mock.patch.object(ranker, "score_candidates", side_effect=AssertionError("scored")), \
                 self.assertRaisesRegex(type(error), "embedding failed"):
                daemon.rank(self.config, self.database, self.llm)

    def test_refresh_runs_the_pipeline_and_tolerates_scoring_failure(self):
        calls = []

        def score(*args: object, **kwargs: object) -> int:
            calls.append("score")
            raise LLMError("down")

        with mock.patch.object(feeds, "update_all", lambda *args, **kwargs: calls.append("fetch") or 5), \
             mock.patch.object(daemon, "prefilter", lambda *args: calls.append("prefilter")), \
             mock.patch.object(extract, "enrich_candidates", lambda *args, **kwargs: calls.append("extract")), \
             mock.patch.object(ranker, "score_candidates", score), \
             self.assertLogs("indefinite_articles.daemon", "WARNING"):
            self.assertEqual(daemon.refresh(self.config, self.database, self.llm), 5)
        self.assertEqual(calls, ["fetch", "prefilter", "extract", "score"])

    def test_send_digest_nothing_to_send(self):
        _, empty = config_with_articles(0)
        self.addCleanup(empty.close)
        with self.assertLogs("indefinite_articles.daemon", "WARNING"):
            self.assertIsNone(daemon.send_digest(self.config, empty))

    def test_send_digest_records_only_when_sent(self):
        sent = []
        with mock.patch.object(mailer, "send", lambda config, message: sent.append(message)):
            daemon.send_digest(self.config, self.database, dry_run=True)
            self.assertEqual((sent, self.database.statistics()["digests"]), ([], 0))
            message = daemon.send_digest(self.config, self.database)
        assert message is not None
        self.assertEqual(sent, [message])
        digest = self.database.find_digest(message["X-Indefinite-Articles-Digest"])
        assert digest is not None
        self.assertEqual(digest["message_id"], message["Message-ID"])
        self.assertEqual(len(self.database.digest_items(digest["id"])), 2)
        self.assertEqual(len(self.database.pool(3)), 1)  # sent articles are not offered again

    def test_send_digest_adds_apple_podcasts_links_to_the_picked_episodes(self) -> None:
        self.config.settings(PodcastSettings).podcasts_per_digest = 1
        self.database.add_article(Entry("https://e/episode", "Episode", "", None, audio_url="https://cdn.e/1.mp3"),
                                  "Show", feed_url="https://e/feed", section="podcasts")
        self.database.connection.commit()
        looked_up: list[str] = []

        def add_links(database: Database, episodes: list[Article]) -> dict[int, str]:
            looked_up.extend(article.title for article in episodes if article.audio_url)
            return {article.id: "https://podcasts.apple.com/x?i=1" for article in episodes if article.audio_url}

        with mock.patch.object(apple_podcasts, "add_links", add_links):
            message = daemon.send_digest(self.config, self.database, dry_run=True)
        assert message is not None
        self.assertEqual(looked_up, ["Episode"])
        self.assertIn("https://podcasts.apple.com/x?i=1", mailer.part_text(message))

    def test_send_digest_survives_broken_debug_report(self):
        with mock.patch.object(self.database, "statistics", side_effect=KeyError("oops")), \
             self.assertLogs("indefinite_articles.daemon", "ERROR"):
            message = daemon.send_digest(self.config, self.database, dry_run=True)
        assert message is not None
        self.assertNotIn("-- debug --", mailer.part_text(message))

    def test_debug_report(self):
        self.config.feeds = [Feed("https://feed/a"), Feed("https://feed/b")]
        self.database.feed_ok("https://feed/a", "A", feeds.CacheValidators())
        self.database.feed_failed("https://feed/removed", "down", 60)  # not configured, so not counted
        ranker.ensure_profile(self.config, self.database)
        status = {"jobs": {"ranking": {"running_since": 1.0}, "inbox poll": {}}, "llm": create_llm(self.config.llm)}
        message = daemon.send_digest(self.config, self.database, dry_run=True, status=status)
        assert message is not None
        text = mailer.part_text(message).split("-- debug --\n", 1)[1]
        lines = text.splitlines()
        self.assertIn("feeds: 2 configured, 0 failing, 1 never fetched", text)
        self.assertIn("selection: 3 candidates, 0 scored", text)
        self.assertIn("timings: select ", text)
        self.assertIn("  inbox poll: idle, not run yet", text)
        self.assertIn("llm stall limits: none learned yet", text)
        self.assertIn("classifier: not trained yet", text)
        per_digest = self.config.settings(ArticleSettings).articles_per_digest
        self.assertEqual(sum(line[:1].isdigit() for line in lines), per_digest)  # one row per item


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.directory)
        self.config_path = self.directory / "config.toml"
        self.config_path.write_text(
            f'[general]\ndatabase = "{self.directory}/data.db"\nfetch_full_articles = false\n'
            '[profile]\ninterests = "Rust"\n'
            '[email]\nto = "you@example.com"\nfrom = "bot@example.org"\n'
            '[[feeds]]\nurl = "https://feed/a"\nname = "Feed A"\ncategory = "Tech"\n'
            '[[feeds]]\nurl = "https://feed/b"\n')

    def _run(self, *argv: str) -> tuple[int, str, str]:
        out, error = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(error), \
             mock.patch("logging.basicConfig"):
            code = cli.main(["-c", str(self.config_path), *argv])
        return code, out.getvalue(), error.getvalue()

    def _database(self) -> Database:
        database = Database(f"{self.directory}/data.db")
        self.addCleanup(database.close)
        return database

    def test_bad_config(self):
        self.config_path.write_text("[general\n")
        code, _, error = self._run("status")
        self.assertEqual(code, 2)
        self.assertIn("indefinite-articles:", error)

    def test_version(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
            cli.main(["--version"])

    def test_rate_records_ratings_until_quit(self) -> None:
        database = self._database()
        for index in range(4):
            database.add_article(Entry(f"https://e/{index}", f"Article {index}", "About it.", None), f"S{index}")
        database.connection.commit()
        answers = iter(["", "what?", "+ more like this", "-", "q"])
        with mock.patch("builtins.input", lambda prompt: next(answers)):
            code, out, _ = self._run("rate")
        self.assertEqual(code, 0)
        self.assertIn("1 like and 1 dislike recorded.", out)
        self.assertEqual(out.count(cli.RATE_HELP), 2)  # at the start, and after "what?"
        rows = database.connection.execute("SELECT rating, comment FROM feedback ORDER BY id").fetchall()
        self.assertEqual([tuple(row) for row in rows], [(1, "more like this"), (-1, "")])
        self.assertEqual(len(database.pool(3)), 2)

    def test_rate_stops_at_count_or_end_of_input(self) -> None:
        database = self._database()
        for index in range(3):
            database.add_article(Entry(f"https://e/{index}", f"Article {index}", "", None), "S")
        database.connection.commit()
        with mock.patch("builtins.input", lambda prompt: "+"):
            self.assertIn("2 likes", self._run("rate", "--count", "2")[1])

        def end_of_input(prompt: str) -> str:
            raise EOFError

        with mock.patch("builtins.input", end_of_input):
            self.assertIn("0 likes and 0 dislikes", self._run("rate")[1])
        with mock.patch("builtins.input", lambda prompt: ""):
            self.assertIn("No more articles to rate.", self._run("rate")[1])

    def test_rate_only_shows_the_chosen_categories(self) -> None:
        database = self._database()
        database.add_article(Entry("https://e/tech", "Tech article", "", None), "Feed A", "Tech")
        database.add_article(Entry("https://e/other", "Other article", "", None), "Feed B")
        database.connection.commit()
        with mock.patch("builtins.input", lambda prompt: ""):
            code, out, _ = self._run("rate", "--category", "tech")
        self.assertEqual(code, 0)
        self.assertIn("Tech article", out)
        self.assertNotIn("Other article", out)
        code, _, error = self._run("rate", "--category", "Gardening")
        self.assertEqual(code, 2)
        self.assertIn("Unknown category: Gardening. Known categories: Tech.", error)

    def test_rate_search_shows_the_closest_articles_first(self) -> None:
        database = self._database()
        for title in ("Gardening in winter", "Rust borrow checker", "Rust release notes"):
            database.add_article(Entry(f"https://e/{title}", title, "", None), "S")
            article_id = database.connection.execute("SELECT id FROM articles WHERE title=?", (title,)).fetchone()[0]
            database.set_embedding(article_id, pack(fake_embedding(title)))
        database.connection.commit()
        llm = mock.Mock(spec=LLM)
        llm.embed.return_value = [fake_embedding("Rust borrow checker")]
        answers = iter(["+", "q"])
        with mock.patch.object(cli, "create_llm", return_value=llm), \
             mock.patch("builtins.input", lambda prompt: next(answers)):
            code, out, _ = self._run("rate", "--search", "Rust borrow checker")
        self.assertEqual(code, 0)
        llm.embed.assert_called_once_with(["Rust borrow checker"], purpose="search")
        self.assertIn("Rust borrow checker", out)
        self.assertNotIn("Gardening", out)
        rated = database.connection.execute(
            "SELECT a.title FROM feedback f JOIN articles a ON a.id = f.article_id").fetchall()
        self.assertEqual([row[0] for row in rated], ["Rust borrow checker"])

    def test_rate_search_fails_cleanly_when_embedding_fails(self) -> None:
        llm = mock.Mock(spec=LLM)
        llm.embed.side_effect = LLMUnavailable("connection refused")
        with mock.patch.object(cli, "create_llm", return_value=llm):
            code, _, error = self._run("rate", "--search", "Rust")
        self.assertEqual(code, 1)
        self.assertIn("Couldn't embed the search text: connection refused", error)

    def test_rate_reads_the_full_text_then_asks_again(self) -> None:
        database = self._database()
        database.add_article(Entry("https://e/long", "Long read", "Short summary.", None), "S")
        database.add_article(Entry("https://e/stored", "Stored", "", None), "S")
        stored = database.connection.execute("SELECT id FROM articles WHERE title='Stored'").fetchone()[0]
        database.set_content(ArticleContent(stored, "Already fetched text.", "ok"))
        database.connection.commit()
        fetched: list[str] = []

        def fetch_page(url: str, max_characters: int, allow_private: bool = False) -> str:
            fetched.append(url)
            if url == "https://e/long":
                return "First paragraph of the page.\nSecond paragraph."
            raise AssertionError("stored text should be used")

        answers = iter(["r", "+", "r", "-"])
        with mock.patch.object(extract, "fetch_page", fetch_page), \
             mock.patch("builtins.input", lambda prompt: next(answers)):
            code, out, _ = self._run("rate")
        self.assertEqual(code, 0)
        self.assertEqual(fetched, ["https://e/long"])
        self.assertIn("First paragraph of the page.\n\nSecond paragraph.", out)
        self.assertIn("Already fetched text.", out)
        self.assertIn("1 like and 1 dislike recorded.", out)

    def test_rate_shows_the_description_of_something_without_a_page(self) -> None:
        database = self._database()
        page = "https://www.youtube.com/watch?v=abc"
        database.add_article(Entry(page, "Film", "What it is about.", None), "Channel", section="videos")
        database.connection.commit()
        answers = iter(["r", "q"])
        with mock.patch.object(extract, "fetch_page", side_effect=AssertionError("nothing to download")), \
             mock.patch("builtins.input", lambda prompt: next(answers)):
            out = self._run("rate")[1]
        self.assertIn("The feed's description:)\n\nWhat it is about.", out)

    def test_rate_says_when_the_full_text_cannot_be_loaded(self) -> None:
        database = self._database()
        database.add_article(Entry("https://e/down", "Down", "", None), "S")
        database.connection.commit()
        answers = iter(["r", "q"])
        with mock.patch.object(extract, "fetch_page", side_effect=OSError("timed out")), \
             mock.patch("builtins.input", lambda prompt: next(answers)):
            out = self._run("rate")[1]
        self.assertIn("Couldn't load the article: timed out", out)

    def test_profile_commands(self):
        self.assertEqual(self._run("profile"), (0, "Rust\n", ""))
        self.assertEqual(self._run("profile", "--set", "Gardening")[1], "profile replaced\n")
        self.assertEqual(self._run("profile")[1], "Gardening\n")
        history = self._run("profile", "--history")[1]
        self.assertLess(history.index("version 1 (initial (from config))"), history.index("version 2 (set manually)"))

    def _editor(self, script: str) -> dict[str, str]:
        """Environment that makes `profile --edit` run `script` (sh, file path in $1) as the editor."""
        editor = Path(self.directory) / "editor"
        editor.write_text("#!/bin/sh\n" + script + "\n")
        editor.chmod(0o755)
        return {"VISUAL": str(editor), "EDITOR": ""}

    def test_profile_edit(self) -> None:
        with mock.patch.dict("os.environ", self._editor('grep -q "^Rust$" "$1" && echo "Rust and Go" > "$1"')):
            self.assertEqual(self._run("profile", "--edit")[:2], (0, "profile replaced\n"))
        self.assertEqual(self._run("profile")[1], "Rust and Go\n")
        self.assertIn("version 2 (set manually)", self._run("profile", "--history")[1])

    def test_profile_edit_keeps_the_profile_when_nothing_is_saved(self) -> None:
        for script, expected_code, expected_out in [("true", 0, "profile unchanged\n"),
                                                    (': > "$1"', 1, "empty profile; nothing changed\n"),
                                                    ("exit 3", 1, "")]:
            with self.subTest(script=script), mock.patch.dict("os.environ", self._editor(script)):
                code, out, _ = self._run("profile", "--edit")
                self.assertEqual((code, out), (expected_code, expected_out))
        self.assertNotIn("version 2", self._run("profile", "--history")[1])

    def test_profile_edit_mentions_pending_feedback(self) -> None:
        database = self._database()
        database.add_article(Entry("https://e/1", "One", "", None), "S")
        article_id = database.connection.execute("SELECT id FROM articles").fetchone()["id"]
        database.connection.commit()
        self._run("profile")  # creates the initial profile
        database.add_feedback(article_id, 1, "")
        database.connection.commit()
        with mock.patch.dict("os.environ", self._editor('echo Go > "$1"')):
            out = self._run("profile", "--edit")[1]
        self.assertIn("1 rating received since the last profile update", out)

    def test_status(self):
        code, out, _ = self._run("status")
        self.assertEqual(code, 0)
        self.assertRegex(out, r"articles\s+0")
        self.assertRegex(out, r"feeds_failing\s+0")
        self.assertRegex(out, r"last_digest\s+never")

    def test_status_counts_unembedded_articles(self) -> None:
        database = self._database()
        database.add_article(Entry("https://e/1", "Article 1", "", None), "Feed A")
        database.connection.commit()
        self.assertRegex(self._run("status")[1], r"embedded\s+0\nunembedded\s+1\n")

    def test_volume(self) -> None:
        self.assertEqual(self._run("volume")[0], 1)  # no history yet
        database = self._database()
        for index in range(4):
            database.add_article(Entry(f"https://e/{index}", f"Article {index}", "", None), "Feed A")
        database.connection.execute("UPDATE articles SET fetched_at = fetched_at - 2.5 * 86400 WHERE id = 1")
        database.connection.execute("UPDATE articles SET fetched_at = fetched_at - 86400 WHERE id > 1")
        database.connection.commit()
        code, out, _ = self._run("volume")
        self.assertEqual(code, 0)
        self.assertEqual(len(out.splitlines()), 25)
        self.assertRegex(out, r"\d\d:00 +1\.5  #{40}\n")
        self.assertIn("-- 1.5 new articles to embed a day, averaged over 2 days", out)

    def test_feeds(self):
        database = self._database()
        database.feed_failed("https://feed/b", "HTTPError: 404", 3600)
        database.connection.commit()
        out = self._run("feeds")[1]
        self.assertIn("Feed A", out)
        self.assertIn("never fetched", out)
        self.assertIn("FAILING x1: HTTPError: 404", out)
        self.assertIn("-- 2 feeds shown, 2 configured", out)
        out = self._run("feeds", "--broken")[1]
        self.assertNotIn("Feed A", out)
        self.assertIn("https://feed/b", out)
        self.assertEqual(self._run("feeds", "--categories")[1], "   1  (none)\n   1  Tech\n   2  total\n")

    def test_digest_dry_run(self):
        code, _, error = self._run("digest", "--dry-run")
        self.assertEqual(code, 1)
        self.assertIn("no candidate articles", error)
        database = self._database()
        database.add_article(Entry("https://e/1", "Something", "", None), "S")
        database.connection.commit()
        with mock.patch.object(mailer, "send", side_effect=AssertionError("sent")):
            code, out, _ = self._run("digest", "-n")
        self.assertEqual(code, 0)
        self.assertIn("1. Something", out)

    def test_feedback_from_file(self):
        database = self._database()
        database.add_article(Entry("https://e/1", "Something", "", None), "S")
        database.record_digest("abcd1234", "<d@x>", [ranker.DigestPick(Article(1, "https://e/1", "Something"), False)])
        message = EmailMessage()
        message["From"] = "you@example.com"
        message["Subject"] = "Re: [rec:abcd1234]"
        message.set_content("+1")
        path = self.directory / "reply.eml"
        path.write_bytes(bytes(message))
        with mock.patch.object(ranker, "update_profile", return_value=False):
            code, out, _ = self._run("feedback", str(path))
            self.assertEqual((code, out.splitlines()[0]), (0, "ok"))
            self.assertIn("liked #1: Something", out)
            self.assertEqual(self._run("feedback", str(path))[:2], (1, "already-processed\n"))

    def test_run_refuses_incomplete_config(self):
        self.config_path.write_text(f'[general]\ndatabase = "{self.directory}/data.db"\n')
        with mock.patch.object(Service, "run", side_effect=AssertionError("started")), \
             self.assertLogs(level="ERROR"):
            self.assertEqual(self._run("run")[0], 1)

    def test_run_refuses_cpu_only(self):
        self.config_path.write_text(self.config_path.read_text() + '[email.smtp]\nhost = "smtp.example.org"\n')
        # Never let a test ask a real local Ollama to download a model.
        patcher = mock.patch.object(LLM, "pull_missing_models")
        patcher.start()
        self.addCleanup(patcher.stop)
        with mock.patch.object(Service, "run", side_effect=AssertionError("started")), \
             mock.patch.object(LLM, "ping", return_value="OK"), \
             mock.patch.object(LLM, "on_cpu_only", return_value=True), \
             self.assertLogs(level="WARNING"):
            self.assertEqual(self._run("run")[0], 78)
        with mock.patch.object(Service, "run", side_effect=AssertionError("started")), \
             mock.patch.object(LLM, "ping", side_effect=LLMError("down")), \
             self.assertLogs(level="WARNING"):
            self.assertEqual(self._run("run")[0], 1)
        # Like the real run(), the stand-in closes the service's database when it returns.
        with mock.patch.object(Service, "run", autospec=True,
                               side_effect=lambda service: service.database.close()) as run, \
             mock.patch.object(LLM, "ping", return_value="OK"), \
             mock.patch.object(LLM, "on_cpu_only", return_value=False), \
             self.assertLogs(level="WARNING"):
            self.assertEqual(self._run("run")[0], 0)
        run.assert_called_once()

    def test_run_pulls_missing_models(self):
        self.config_path.write_text(self.config_path.read_text() + '[email.smtp]\nhost = "smtp.example.org"\n')
        with mock.patch.object(Service, "run", side_effect=AssertionError("started")), \
             mock.patch.object(LLM, "pull_missing_models", side_effect=LLMError("no space left")) as pull, \
             mock.patch.object(LLM, "ping", side_effect=AssertionError("pinged")), \
             self.assertLogs(level="ERROR") as logs:
            self.assertEqual(self._run("run")[0], 1)
        pull.assert_called_once()
        self.assertIn("cannot start: no space left", "\n".join(logs.output))
        self.config_path.write_text(self.config_path.read_text() + '[llm]\npull_models = false\n')
        with mock.patch.object(Service, "run", side_effect=AssertionError("started")), \
             mock.patch.object(LLM, "pull_missing_models", side_effect=AssertionError("pulled")), \
             mock.patch.object(LLM, "ping", side_effect=LLMError("down")), \
             self.assertLogs(level="WARNING"):
            self.assertEqual(self._run("run")[0], 1)

    def test_check(self):
        with mock.patch.object(LLM, "ping", return_value="OK"), \
             mock.patch.object(LLM, "embed", return_value=[[0.0] * 768]), \
             mock.patch.object(feeds, "fetch", return_value=b"<rss><channel><item><title>T</title>"
                                                             b"<link>https://e/1</link></item></channel></rss>"):
            code, out, _ = self._run("check", "--feeds", "1")
        self.assertEqual(code, 0)
        self.assertIn("[warn] config: email.smtp.host is not set", out)
        self.assertIn("embeddings qwen3-embedding:0.6b: 768 dimensions", out)
        self.assertIn("[ok]   feed Feed A: 1 entries", out)
        with mock.patch.object(LLM, "ping", side_effect=LLMError("down")), \
             mock.patch.object(LLM, "embed", side_effect=LLMError("down")), \
             mock.patch.object(mailer, "send", side_effect=OSError("refused")):
            code, out, _ = self._run("check", "--feeds", "0", "--send-test")
        self.assertEqual(code, 1)
        self.assertIn("[FAIL] LLM: down", out)
        self.assertIn("[FAIL] SMTP: refused", out)


if __name__ == "__main__":
    unittest.main()
