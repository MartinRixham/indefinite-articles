# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A Fedora service (Python 3.14 on Fedora 44, 3.15 on Fedora 45; stdlib + numpy only) that fetches ~500 RSS/Atom feeds (podcasts included), ranks the articles, podcast episodes and videos with a local LLM (Ollama or llama.cpp, via the OpenAI-compatible `/v1` API), emails a daily digest, and learns from the user's email replies. See README.md for the user-facing description and config.

## Commands

```sh
make test                                                     # all tests (what CI runs)
PYTHONPATH=src:tests python3 -m unittest test_indefinite_articles.EndToEndTests.test_digest_and_feedback_cycle   # one test
PYTHONPATH=src python3 -m indefinite_articles -c dist/indefinite-articles.toml <command>   # run the CLI from source
npx pyright src tests                                         # type check; keep it at 0 errors
make container-rpm                                            # build the RPM in a Fedora container (podman)
```

There is no virtualenv: numpy comes from the system Python. Tests need no network or LLM. `tests/fake_llm.py` holds `FakeLLM`, an in-process HTTP server (started by `test_indefinite_articles.py` and `language_model/test_assistant.py`) that answers chat and embedding requests based on the prompt text, plus Ollama's `/api/ps`, `/api/tags` and `/api/pull` (`FakeLLM.installed`, `pulled`, `pull_error`). `FakeLLM.do_POST` recognizes each request by a marker string in its prompt: `Article to rate:` (scoring), `interpret a reader` (reply parsing), `maintain a concise profile` (profile update) and `short phrases for a search engine` (profile phrases); all four prompts live in `language_model/assistant.py`. If you reword one of those prompts, update the fake too. Setting `FakeLLM.answer` makes it give that reply to every chat request; `tests/language_model/test_assistant.py` uses it to test unusable answers. The tests load the shipped config `dist/indefinite-articles.toml` (with `:memory:` as the database) on top of `dist/defaults.toml`, so both files must stay valid.

## Architecture

Layout of `src/indefinite_articles/`: `cli`, `config` (with `llm_config` and `email_config` for those sections), `daemon` (the pipeline steps the CLI and the service share) and `service` sit at the top; the rest is in subpackages: `fetching/` (feeds, entries, full-text extraction), `ranking/` (embeddings, classifier, LLM scoring, profile), `language_model/` (the `LLM` client, the `ClaudeCode` chat client it can delegate to, and `Assistant`), `mail/` (digest and its templates, SMTP, IMAP, reply parsing) and `storage/` (`Database`, `Article`). `tests/` mirrors this layout (each test subdirectory has an `__init__.py` so `unittest discover` finds it); `tests/fake_llm.py` stays at the top and is imported as `fake_llm`.

Pipeline:

1. **Fetch.** `feeds.update_all` fetches feeds with conditional GET (ETag/Last-Modified) and exponential backoff for failing feeds, then stores new articles. Articles are deduplicated by `title_key`. Podcast episodes are articles with an `audio_url` (`Article.is_podcast`); `parsed_feed._mark_podcast_episodes` decides which audio enclosures count, so read-aloud audio on article feeds doesn't. Videos are articles with a `video_url`, set by `parsed_feed._mark_videos` (a video site's page, see `video_page.is_video_page`, or a video enclosure); `ParsedFeed.parse` drops YouTube Shorts. `Article.format` tells the three apart; `database._HAS_FORMAT` holds the same conditions in SQL.
2. **Pre-filter.** `ranking/embed.py` embeds every new article and scores it by cosine similarity against phrases from the reader profile and against recent likes and dislikes. Once there are `MIN_PER_CLASS` likes and dislikes, a numpy logistic-regression classifier (`classifier.Classifier`, trained in `embed.py`) is blended in. The result is stored in `articles.prefilter`.
3. **Extract.** `extract.enrich_candidates` downloads the full text for the shortlist only. It refuses private addresses unless the config allows them.
4. **Score.** `ranker.score_candidates` LLM-scores each shortlisted article in its own request (`Assistant.score_article`). The prompt starts with an identical prefix (`Assistant.score_prefix`: profile + examples) so the LLM server can reuse its KV cache. Scores are tied to `score_profile_id`, so a profile change triggers rescoring.
5. **Digest.** `ranker.select` (articles, podcast episodes and videos have separate shortlists and digest quotas, see `ranker._quotas`: `max_podcast_candidates`, `podcasts_per_digest`, `max_video_candidates`, `videos_per_digest`; episodes and then videos come last, numbered on from the articles; the top picks are chosen greedily, each losing up to `diversity` points for embedding similarity to one already picked, after centring the candidates' vectors), then `apple_podcasts.add_links` looks up Apple Podcasts links for the picked episodes only (iTunes Search API, at most `TIME_BUDGET` seconds; the show's id is cached in `feeds.apple_id`, `''` meaning not found, rechecked weekly), then `digest.Digest`, which fills in `mail/templates/digest.txt`, `mail/templates/digest.html` and `mail/templates/instructions.txt` (package data, listed in `pyproject.toml`). Template files are made of `@@ name` sections with `string.Template` `$placeholders`; a line whose placeholders are all empty is left out. The digest **never calls the LLM**. If nothing has been scored, it falls back to heuristics (source ratings and recency) and the email says so.
6. **Replies.** `inbox.poll` reads replies over IMAP (`InboxPoll` handles each folder, `reply_handling.handle_message` each reply). `replies._parse_structured` handles `+1 -2` style ratings; lines it can't parse go to the LLM (`Assistant.interpret_reply`). `ranker.update_profile` rewrites the reader profile (`Assistant.rewrite_profile`). Each reply is processed exactly once: its feedback and the "processed" marker are committed in the same transaction.
7. **Rating at the terminal.** `indefinite-articles rate` shows unsent, unrated articles in the order `ranking/rating_queue.py` gives (random, a random feed first; the profile and classifier play no part) and stores ratings with `Database.add_feedback`, like a reply. Rated articles are left out of `pool`/`candidates` and kept by `prune` even though they were never sent. The service notices them at its next inbox poll (`ranker.feedback_pending`), which asks for a ranking round; that round rewrites the profile first, and the feedback signature changes.

`service.Service` runs feed fetching, ranking and inbox polling on separate daemon threads, so a slow LLM can't delay the digest or the fetch. The fetch thread only downloads feeds (step 1); the ranking thread rewrites the profile if feedback is pending (`ranker.update_profile`), then runs steps 2–4 in order (`daemon.rank`), so scoring never starts on half-finished embeddings or an outdated profile, and the profile rewrite, embedding and scoring don't compete for the LLM server. The inbox thread only reads replies and sets `rank_wanted` when feedback is pending; feedback that arrives during a ranking round waits for the next one. The main thread sends the digest and prunes old data. **Each thread has its own `Database` connection** (SQLite in WAL mode), so never share a `Database` across threads. `rank_wanted` (a `threading.Event`) wakes the ranking thread after a fetch or when feedback is pending; it doesn't run before the first fetch has finished (`first_fetch_done`).

`llm.LLM` streams responses and, through `wait_limits.WaitLimits`, learns the slowest normal response time for each request kind, then cuts off a stream that stalls (`STALL_FACTOR`, `MIN_STALL`). Requests are also cut off when the next digest is due (`deadline`). Raise `LLMUnavailable`/`LLMError` (in `language_model/errors.py`) and let callers degrade gracefully. At start-up `cli` has Ollama download any missing `model`/`embedding_model` (`LLM.pull_missing_models`, `/api/pull`; `pull_models` in the config). The service refuses to start if Ollama is running the model on the CPU only (`require_gpu`); in that case `cli` exits with code 78, which the systemd unit treats as "don't restart".

`provider.create_llm` builds the `LLM` for `llm.provider`; use it rather than constructing `LLM` directly. `LLM` delegates chat requests to its `chat_client` (the `llm.ChatClient` protocol) if it has one; embeddings still go to `base_url`. `claude_code.ClaudeCode` (`provider = "claude-code"`) is a chat client that runs `claude -p` once per request, without tools and on the user's subscription. Failures that would also hit the next request (usage limit, sign-in) raise `LLMUnavailable`, so scoring stops instead of running through the list. Unless `claude_command` is set, `claude_code_program.ClaudeCodeProgram` downloads the program next to the database (SHA-256 checked), on first use and, for updates, in `pull_missing_models`. `tests/language_model/test_claude_code.py` uses a stand-in script for `claude`.

`assistant.Assistant` wraps an `LLM` and holds every chat prompt. Its methods (`score_article`, `rewrite_profile`, `interpret_reply`, `profile_phrases`) return domain values and raise `LLMError` when the answer can't be used; callers keep their fallbacks. Chat requests turn the model's thinking off, except `rewrite_profile` (`LLM.chat(thinking=True)`), which runs only after feedback. The pipeline functions still take an `LLM` and build an `Assistant` from it, and embeddings go straight to `LLM.embed`.

Schema changes: `database.SCHEMA` uses `CREATE TABLE IF NOT EXISTS`. New columns on existing tables must also be added to `_ADDED_COLUMNS` in `database.py`, which `Database._migrate` turns into `ALTER TABLE ADD COLUMN`s, and `test_migration_from_old_schema` (in `tests/fetching/test_extract.py`) covers this.

## Packaging

- `dist/` holds the files installed to `/etc` and systemd: the config (`indefinite-articles.toml` for the user's email and preferences; `defaults.toml` for everything else, loaded first by `config.load` and overridden by the main file, so users who leave it unedited get updated defaults on upgrade), `feeds.d/default.opml`, the unit file, sysusers and the Ollama iGPU drop-in.
- `packaging/indefinite-articles.spec` builds the RPM. The `Containerfile` installs that RPM, so container paths match the RPM's.
- The version lives in `src/indefinite_articles/__init__.py` (`__version__`); `pyproject.toml` (via `tool.setuptools.dynamic`) and the Makefile read it from there. The spec file's `Version:` and its newest `%changelog` entry must match it; `tests/test_version.py` checks this, so a release means editing `__init__.py` and the spec (`Version:` plus a new changelog entry).
- CI (`.github/workflows/build.yml`) runs the tests, then builds the RPM on Fedora 44 and 45, then publishes the container image to ghcr.

## Code style

Prefer delegation to class inheritance: give a class the object it needs (typed as a `Protocol` if there are several kinds) instead of subclassing one of our own classes. Subclassing is for what Python or a library requires: exceptions, `HTMLParser`, `BaseHTTPRequestHandler`, `unittest.TestCase` and the like.

A class with a non-trivial amount of code gets its own file, named after it. Small dataclasses, exceptions and protocols may stay next to the code that uses them.

No single-character identifiers and no abbreviations, anywhere in the code or tests. This covers variables, parameters, attributes, functions, classes, modules, constants, loop and comprehension variables, lambda arguments, `except ... as` names and format placeholders. Write `config`, not `cfg`; likewise `database`, `message`, `connection`, `error`, `vectors`, `article`, `row`, `match`, `key`/`value`, `weights`/`bias`, `like_count` (not `n_like`) and `seconds` (not `secs`).

Exceptions:
- `_` for a value that is deliberately ignored.
- Python conventions: `self`, `cls`, `args`, `kwargs`, `argv`, and `np` for numpy.
- Acronyms that are the normal name for the thing: `llm`, `url`, `html`, `json`, `sql`, `imap`, `smtp`, `ssl`, `ip`, `id`/`ids`, `uid`, `etag`, `guid`, `opml`, `rss`, `L2`.
- Names fixed from outside: parameters of overridden library methods (e.g. `attrs` in `handle_starttag`), stdlib and third-party attributes and keyword arguments, TOML config keys (e.g. `max_prompt_chars`, `article_chars`), CLI flags and database column names.

Every function parameter has a type annotation, in `src/` and `tests/` alike. This includes `*args`/`**kwargs`, overridden library methods (copy the typeshed signature) and nested helper functions. Only `self`, `cls` and lambda parameters are exempt, because Python has no syntax for annotating a lambda parameter. Every public function and method (any name not starting with `_`, plus dunder methods such as `__eq__`) declares a return type, in `src/` and `tests/` alike; that includes `-> None` on test methods, `setUp` and overridden library methods. The exception is `__init__`, which doesn't need `-> None`. Use `Config`, `Database`, `threading.Event | None` for `stop`, `EmailMessage` for messages, and `article.Article` for a stored article (the `Database` methods that return articles build it with `Article.from_row`; tests construct it directly).

Commit messages are short, sentence-style summaries ending with a period (e.g. "Feed fetch, scoring and digest on separate threads.").
