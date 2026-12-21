# Indefinite Articles

A small Fedora service that emails you a daily list of articles, podcast episodes and videos,
of articles in other languages with a Google Translate link, and of research papers with a link
to a free copy where there is one, and of films, theatre and exhibitions on in London.
It picks them with a **local LLM** and learns what you like from **your replies to the email**.

How it works:

1. Every hour it fetches about 500 RSS/Atom feeds across 32 categories, plus any you add,
   and saves new articles to SQLite. That's typically a few thousand articles a day.
2. A small embedding model gives every article a quick first-pass rank against your
   reader profile and the articles you liked and disliked. Once you have rated at least
   5 of each, a small classifier trained on every rating you have given (newer ones count
   more) does the like/dislike part. Only the best ~150 (plus some random picks, so it
   keeps learning) go on to the next steps.
3. For those, it downloads the page and extracts the article text. A local LLM
   (Ollama or llama.cpp) then reads each one and scores it from 0 to 10, using your
   *reader profile* plus your latest likes and dislikes.
4. At `digest_time` it emails you the top articles. Two "something different" picks are
   added so it keeps finding out what else you might like. Below them come the top
   podcast episodes (`podcasts_per_digest`, default 3), videos (`videos_per_digest`,
   default 3), articles in other languages (`foreign_per_digest`, default 3), research papers
   (`journals_per_digest`, default 3) and what's on in London (`films_per_digest`, `theatre_per_digest`, `exhibitions_per_digest`), numbered on from the articles so you rate them the same way.
5. Every 5 minutes it checks the mailbox over IMAP for your replies. It records your likes,
   dislikes and comments, and can reply to confirm what it understood. The next ranking
   round then has the LLM rewrite your reader profile before it embeds and scores
   articles against it.

It targets Fedora 44 (Python 3.14) and Fedora 45 (Python 3.15), and needs only Python, numpy and a local LLM server.

## Build the RPM

```sh
make container-rpm        # builds in a clean Fedora container with podman, no root needed
# or, on a Fedora machine with build tools installed:
sudo dnf install rpm-build python3-devel pyproject-rpm-macros systemd-rpm-macros python3-numpy
make rpm
```

The packages are written to `build/rpmbuild/RPMS/noarch/` and `build/rpmbuild/SRPMS/`.

## Install and set up

```sh
sudo dnf install ./indefinite-articles-*.noarch.rpm

# 1. A local LLM (Ollama is in the Fedora repos)
sudo dnf install ollama ollama-rocm     # ollama-rocm: AMD GPUs, including integrated Radeon
sudo systemctl enable --now ollama
ollama pull qwen3:14b                   # ~9 GB; or qwen3:30b-a3b-instruct-2507, gemma3:27b, qwen3:8b ...
ollama pull qwen3-embedding:0.6b        # small (639 MB) model for the first-pass ranking
                                        # (the service also downloads missing models
                                        #  when it starts: pull_models in defaults.toml)

# 2. Configure email and your starting interests
sudoedit /etc/indefinite-articles/indefinite-articles.toml

# 3. Test everything, then start the service
sudo -u indefinite-articles indefinite-articles check --send-test
sudo systemctl enable --now indefinite-articles
journalctl -u indefinite-articles -f
```

Default settings (ranking, fetching, the LLM model and endpoint) are in
`/etc/indefinite-articles/defaults.toml`. Leave that file unedited and each upgrade brings the
latest defaults. To change one of its settings, copy it into `indefinite-articles.toml` under
the same `[section]` header; settings there override `defaults.toml`. (If you edit
`defaults.toml` itself, RPM keeps your copy and saves upgrades as `defaults.toml.rpmnew`.)

Use a dedicated mailbox (e.g. `indefinite-articles@yourdomain`) as `from`. It sends the digests and
receives your replies. For Gmail or Fastmail, use an app password. Only replies **from**
`email.to` (or `allowed_senders`) are read. Other mail in the mailbox is left alone.

## Use Claude instead of a local LLM

With a Claude subscription, Claude can do the scoring, reply reading and profile rewriting
through [Claude Code](https://code.claude.com/docs), so you don't need a GPU that can run a
large model. Claude has no embedding models, so keep Ollama for the first-pass ranking; the
service then only downloads and uses `embedding_model`.

```sh
# 1. Create a token for your subscription (valid for a year) and save it.
#    Run setup-token on any machine where you have Claude Code.
claude setup-token
sudo install -m 640 -g indefinite-articles /dev/null /etc/indefinite-articles/claude-token
sudoedit /etc/indefinite-articles/claude-token

# 2. Add this to /etc/indefinite-articles/indefinite-articles.toml:
#      [llm]
#      provider = "claude-code"
#      claude_token_file = "claude-token"
sudoedit /etc/indefinite-articles/indefinite-articles.toml

sudo -u indefinite-articles indefinite-articles check
sudo systemctl restart indefinite-articles
```

* The service downloads its own copy of Claude Code (about 400 MB) to
  `/var/lib/indefinite-articles/claude-code` when first needed, checks its SHA-256, and
  updates it to the stable version each time the service starts. To use a copy you
  installed, set `claude_command` to its path (the service can't see `/home`).
* Your profile, ratings, email replies and the article text are sent to Anthropic.
* Requests count towards your plan's usage limits, shared with your own use of Claude. When
  a limit is reached, scoring stops and the next ranking round tries again; the digest still
  goes out. Lower `max_candidates` to use less.
* `ANTHROPIC_API_KEY` is ignored, so requests are never billed to an API account by accident.
* `claude_model` (Haiku 5.5) scores articles and reads replies. Profile rewrites, which run
  only after feedback, use `claude_profile_model` (Opus 5.5).
* In a container, put the token in a podman secret and set
  `claude_token_file = "/run/secrets/claude-token"`.

## Run in a container

Each push to `main` publishes `ghcr.io/martinrixham/indefinite-articles:edge`. Each `v*`
tag publishes `:latest`, `:X.Y.Z` and `:X.Y`. Images are built for amd64 and arm64. The
image installs the same RPM, so the paths match those above. It runs as the
unprivileged `indefinite-articles` user (UID 999).

```sh
# Config: start from the packaged one. It must be readable by UID 999 inside the
# container, so keep passwords out of it and use podman secrets instead.
podman run --rm --entrypoint cat ghcr.io/martinrixham/indefinite-articles \
  /etc/indefinite-articles/indefinite-articles.toml > indefinite-articles.toml
chmod 644 indefinite-articles.toml
#   set password_file = "/run/secrets/smtp-password" under [email.smtp]
#   and password_file = "/run/secrets/imap-password" under [email.imap]
printf '%s' 'app-password' | podman secret create smtp-password -
printf '%s' 'app-password' | podman secret create imap-password -

podman run -d --name indefinite-articles \
  --network=host \
  -e TZ=Europe/London \
  -v indefinite-articles:/var/lib/indefinite-articles \
  -v ./indefinite-articles.toml:/etc/indefinite-articles/indefinite-articles.toml:ro,Z \
  --secret smtp-password,uid=999,mode=0400 \
  --secret imap-password,uid=999,mode=0400 \
  ghcr.io/martinrixham/indefinite-articles

podman exec indefinite-articles indefinite-articles check --send-test
podman logs -f indefinite-articles
```

* Only `indefinite-articles.toml` is mounted, so `defaults.toml` comes from the image and
  is updated with it. Put overrides (such as `[llm] base_url`) in your
  `indefinite-articles.toml`.
* `--network=host` lets the default `base_url` (`http://127.0.0.1:11434/v1`) reach Ollama
  on the host. Without it, point `base_url` at `http://host.containers.internal:11434/v1`
  and make Ollama listen on more than localhost (`OLLAMA_HOST=0.0.0.0`).
* `digest_time` uses the container's time zone, so set `TZ`.
* The container doesn't need the GPU, but the host's Ollama must be using it, or the
  service exits at startup (`require_gpu`). For integrated Radeon GPUs, install
  `ollama-rocm` on the host and add `Environment=OLLAMA_IGPU_ENABLE=1` with
  `sudo systemctl edit ollama`. Add `Environment=OLLAMA_CONTEXT_LENGTH=8192` there too, so
  scoring prompts fit (see "Context size" below). The RPM does both for you; the image can't.
* The other commands work the same way: `podman exec indefinite-articles indefinite-articles status`.

To run it under systemd, save this as
`~/.config/containers/systemd/indefinite-articles.container` (Quadlet), then run
`systemctl --user daemon-reload && systemctl --user start indefinite-articles`.
Run `loginctl enable-linger` once so it keeps running after you log out.

```ini
[Container]
Image=ghcr.io/martinrixham/indefinite-articles:latest
Network=host
Environment=TZ=Europe/London
Volume=indefinite-articles:/var/lib/indefinite-articles
Volume=%h/indefinite-articles.toml:/etc/indefinite-articles/indefinite-articles.toml:ro,Z
Secret=smtp-password,uid=999,mode=0400
Secret=imap-password,uid=999,mode=0400
AutoUpdate=registry

[Service]
Restart=on-failure
# Wait for Ollama to come up instead of giving up after 5 quick retries.
RestartSec=30s
# 78: the model is running on the CPU only (no usable GPU); don't keep retrying.
RestartPreventExitStatus=78

[Install]
WantedBy=default.target
```

## Feeds

All feeds come from files in `/etc/indefinite-articles/feeds.d/`:

* `default.opml` ships with about 500 feeds. Every one was checked to be working and
  active. They cover tech, programming, Linux, security, AI, research papers,
  science, space, medicine, climate, economics, business, world news, politics, long-form
  essays, history, philosophy, books, design, cities, food, sports, gaming and more.
  It is a config file, so your edits survive upgrades.
* The `Podcasts` category has about 50 podcasts (science, history, economics, tech,
  programming, security, interviews). Episodes have their own shortlist
  (`max_podcast_candidates`), so the far more numerous articles can't crowd them out. The
  LLM judges an episode by its show notes (from the feed, or the episode's web page).
  Set `podcasts_per_digest = 0` for no podcasts.
* Each episode in the digest gets an **Apple Podcasts link** when Apple lists it. The
  episodes picked for the digest are looked up in Apple's public iTunes Search API as
  it is sent, which tells Apple which podcasts you are sent (nothing else is sent).
  Apple lists new episodes a few hours after they come out, so a very fresh episode may
  not have a link yet. Set `apple_podcasts_links = false` to turn this off.
* The `Videos` category has about 200 YouTube channels (science, engineering, programming,
  history, economics, cities, documentaries). To add a channel, use
  `https://www.youtube.com/feeds/videos.xml?channel_id=` followed by its channel id. Videos
  have their own shortlist (`max_video_candidates`), and the LLM judges them by their
  title and description. YouTube Shorts, live streams (and recordings of them) and videos
  under 10 minutes are skipped; change this with `live_videos` and `min_video_minutes`.
  YouTube's feeds don't give the length, so the service downloads the pages of shortlisted
  videos to find it. A video whose length can't be found is kept. Set `videos_per_digest = 0`
  for no videos.
* The `In Other Languages` category has about 160 news, science and technology feeds that aren't
  in English. Articles in other languages get their own section of the digest, each
  with a **Google Translate link** that opens the page in English. They have their own
  shortlist (`max_foreign_candidates`), and the LLM judges them by their topic. Google
  only learns of an article when you open its link. Set `foreign_per_digest = 0` for no such articles.
* The `Research Papers` category has arXiv and about 160 journals, mostly in the sciences and
  mathematics (Nature, Science, Cell, Physical Review, Annals of Mathematics, Inventiones and others).
  News, editorials, letters and corrections in journals' feeds are skipped where the publisher labels them. Papers get their own section at the end of the digest and
  their own shortlist (`max_journal_candidates`). Many journals are paywalled, so the LLM often
  judges a paper by its abstract. Set `journals_per_digest = 0` for no papers.
* Each journal paper in the digest gets a **free copy link** when its publisher or authors have
  made one public (on the journal's site, a preprint server or a university repository). The papers
  picked for the digest are looked up in [OpenAlex](https://openalex.org) as it is sent, which tells
  OpenAlex which papers you are sent (nothing else is sent). A paper without a known free copy gets
  a Google Scholar search link instead, since copies often appear later. Set
  `open_access_links = false` to turn the lookup off.
* **Films showing in London** don't come from a feed but from the listings of about 125 cinemas
  that [Clusterflick](https://clusterflick.com) collects and publishes under CC BY 4.0. A film is a candidate
  while a cinema is showing it in the next `film_days` (default 7) days, and is sent at most once. The
  digest shows its next screenings, at up to three cinemas, with booking links; its title links to
  Clusterflick's page with all of them, whose text (with the synopsis and review scores) the LLM judges it by. Ratings
  also teach which directors you like. Sold-out screenings, mystery films and double bills are left
  out. Set `films_per_digest = 0` for no films; nothing is then downloaded. If you upgrade with your own edited
  `indefinite-articles.toml`, add `films_per_digest = 4` to its `[general]` table to turn the section on.
* **Theatre and exhibitions in London** are listed with the films, and come from
  [Data Thistle](https://www.datathistle.com)'s events API. They need a free access token: register, choose "Get
  Access Token" on the [API page](https://api.datathistle.com), and save it where only the service can read it:

  ```sh
  sudo install -m 640 -g indefinite-articles /dev/null /etc/indefinite-articles/data-thistle-token
  sudoedit /etc/indefinite-articles/data-thistle-token
  # then, under [general] in /etc/indefinite-articles/indefinite-articles.toml:
  #   data_thistle_token_file = "data-thistle-token"
  #   theatre_per_digest = 3
  #   exhibitions_per_digest = 3
  ```

  Without a token there are none. Each has its own shortlist (`max_theatre_candidates`, `max_exhibition_candidates`)
  and is a candidate while it is on in the next `theatre_days` (default 7) or `exhibition_days` (default 14) days. The LLM judges
  them by their description only, since Data Thistle doesn't let programs follow its links. The listings are
  refreshed every 20 hours, which takes about 720 of the free plan's 1000 requests a month, so don't share the
  token with another program. Its coverage of theatre is broad; some exhibitions are missing. Stand-up comedy, tours,
  workshops and courses are left out.
* The feeds file says which section of the digest a feed's entries go in: `section="podcasts"`,
  `"videos"`, `"foreign"` (other languages), `"journals"` (research papers) or `"articles"` (the default), on a feed's
  `<outline>` or on its category's. All entries of a feed go in the same section, so a feed that
  mixes kinds goes where most of its entries belong. If you keep your own edited
  `default.opml` through an upgrade, copy these attributes from `default.opml.rpmnew`;
  without them podcasts, videos and papers are listed as articles.
* To add your own, put any OPML export from another feed reader in that directory, or a
  `.txt` file with one feed URL per line (`# Category` lines set the category;
  these feeds are all articles). In an OPML export from a podcast app, add `section="podcasts"` to
  the `<outline>` around the feeds, or to each feed.
* To skip whole categories, set
  `exclude_categories = ["Sports", "Gaming"]` in `indefinite-articles.toml`.

You don't need to trim the list for relevance. Everything gets the cheap first-pass rank,
and it learns from your replies which topics and sources to show you. A broad list mostly
gives it more to choose from.

`sudo -u indefinite-articles indefinite-articles feeds --categories` counts feeds per category.
`indefinite-articles feeds --broken` lists feeds whose last fetch failed; those are retried with
exponential backoff, up to once a day. `status` and the digest's diagnostics count a feed as
failing only after five failed fetches in a row, so brief outages don't show up there.

## Replying

Any of these work. You can mix them:

```
+1 +4 -2
3 like - more deep dives on compilers please
5 no, I don't care about crypto
Loved the Rust one. Less US politics generally.
```

Lines it can't parse go to the LLM, which works out what you meant. Quoted text from the
original email is ignored.

### Rating more articles at the terminal

The digest only shows articles that already match your profile, so you never get to say
you like something it isn't showing you. When you have time, log in to the server and run
`sudo -u indefinite-articles indefinite-articles rate`. It shows unrated articles one at a
time in random order, whatever your profile says (a random feed first, so busy feeds don't
dominate). Type `+` or `-` (optionally followed by a comment), `r` to read
the full article text in a pager (`$PAGER`, else `less`), Enter to skip, `q` to stop. Each rating is saved straight away and counts like one from an email reply;
articles you rate this way are left out of later digests. Add `--category NAME` (as often
as you like; `feeds --categories` lists them) to rate only articles from feeds in those
categories. Add `--search TEXT` to see the articles closest in meaning to TEXT first
(by their embeddings), e.g. `rate --search "urban beekeeping"`, to tell it about a subject
you'd like more (or less) of; articles fetched since the last ranking round aren't embedded
yet and are left out.

## Commands

Run these as the service user so they can use its database: `sudo -u indefinite-articles indefinite-articles …`

| command | what it does |
|---|---|
| `indefinite-articles check [--send-test]` | test the LLM, feeds, IMAP and SMTP |
| `indefinite-articles fetch` | fetch feeds and score new articles now |
| `indefinite-articles digest [--dry-run]` | send (or just print) a digest now |
| `indefinite-articles poll` | read replies now |
| `indefinite-articles rate [--count N] [--category NAME] [--search TEXT]` | rate more articles at the terminal (see below) |
| `indefinite-articles feedback reply.eml` | process a reply saved to a file |
| `indefinite-articles profile [--history] [--edit] [--set TEXT]` | show, review, edit (in `$VISUAL`/`$EDITOR`) or replace the learned profile |
| `indefinite-articles status` | database statistics |
| `indefinite-articles feeds [--broken] [--categories]` | feed health: articles per week, your likes, errors |
| `indefinite-articles volume` | average number of new articles to embed fetched in each hour of the day, over the last 30 days (leaves out those already older than `max_article_age_days`) |
| `indefinite-articles extract URL` | show the article text the LLM would see for a page |

## Notes

* **Hardware.** Embedding a few thousand articles a day takes a few minutes of CPU in
  total. Each article is scored in its own request, so every score uses the same scale.
  The profile and examples come first in every prompt and stay the same between requests,
  so Ollama and llama-server reuse their cached work and only process the article itself:
  a 14B model on CPU takes roughly 10–30 s per article. With about 150 articles a day that
  runs in the background after each hourly fetch, so the digest goes out quickly. The fetches
  are lined up with `digest_time`, so the last one before the digest has a whole interval
  to score what it brings. When a
  reply changes your profile, only the `rescore_top` (default 30) best-ranked articles are
  scored again; the rest keep their earlier score. With no GPU, lower `max_candidates` or use a smaller model (`qwen3:8b` or `qwen3:4b`).
* **No embedding model?** Set `embedding_model = ""` and it falls back to the newest
  articles, balanced across sources. With hundreds of feeds, that misses most of the
  good articles.
* **Article text.** Pages are downloaded with 4 parallel workers, once per article.
  If a page fails (paywall, HTTP 403, PDF, or a page built by JavaScript), the feed's
  summary is used instead. Links that point at localhost or private network addresses
  are refused unless `allow_private_addresses = true`. Set `fetch_full_articles = false`
  to judge on feed summaries only.
* All the settings named here are in `defaults.toml`; override them in `indefinite-articles.toml`.
* **Context size.** Scoring requests stay under `llm.max_prompt_chars` (about 24,000
  characters, roughly 7,000 tokens), because Ollama silently cuts off a prompt longer than
  its context. Ollama's default context is 4,096 tokens; the package's drop-in for
  `ollama.service` raises it to 8,192 so these prompts fit. With more RAM, run
  `sudo systemctl edit ollama`, add `Environment=OLLAMA_CONTEXT_LENGTH=16384`, then raise
  `max_prompt_chars` to about 50000.
* **If the LLM is down,** the digest still goes out. It is ranked by your past ratings of
  each source and by how recent each article is, and the email says so.
* **Data** is stored in `/var/lib/indefinite-articles/indefinite-articles.db`. Delete it to start over.
* **Security.** The sender check uses the `From:` header, which can be forged. The worst
  someone could do with a forged reply is skew your recommendations. If that matters,
  use a private mailbox address.
