"""Collect the text blocks of a web page, for `extract` to choose the main text from."""

import re
from html.parser import HTMLParser

# Never text: always skipped.
SKIP_TAGS = {"script", "style", "noscript", "svg", "form", "button", "iframe", "template",
             "select", "figure"}
# Usually page chrome, but some sites wrap their whole page in one: dropped only if the
# article still has enough text without them.
NOISE_TAGS = {"nav", "header", "footer", "aside"}
BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "li", "blockquote", "pre", "td", "dd"}
VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
             "param", "source", "track", "wbr"}
NOISE_RE = re.compile(r"comment|share|social|related|newsletter|subscribe|promo|advert|"
                      r"cookie|banner|sidebar|popup|modal|breadcrumb|footer|menu", re.I)
CONTENT_RE = re.compile(r"content|article|post|body|entry|main|story|text", re.I)


def _is_noise(attributes: str) -> bool:
    """True for containers like class="share-buttons", but not class="post-content share-on"."""
    tokens = attributes.split()
    return any(NOISE_RE.search(token) for token in tokens) and not any(CONTENT_RE.search(token) for token in tokens)


class PageExtractor(HTMLParser):
    """Collects text blocks, noting whether each is inside <article>/<main>."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, bool, bool]] = []  # (tag, skipping, noisy)
        # (text, container level: 2 article, 1 main, 0 other, inside a noisy container)
        self.blocks: list[tuple[str, int, bool]] = []
        self.buffer: list[str] = []
        self.in_article = 0
        self.in_main = 0
        self.metadata: dict[str, str] = {}
        self.title = ""
        self._in_title = False

    @property
    def _skipping(self):
        return bool(self.stack) and self.stack[-1][1]

    @property
    def _noisy(self):
        return bool(self.stack) and self.stack[-1][2]

    def _flush(self):
        text = re.sub(r"\s+", " ", "".join(self.buffer)).strip()
        self.buffer = []
        if text:
            level = 2 if self.in_article else 1 if self.in_main else 0
            self.blocks.append((text, level, self._noisy))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "meta":
            key = (attributes.get("property") or attributes.get("name") or "").lower()
            content = attributes.get("content")
            if key in ("description", "og:description", "twitter:description") and content:
                self.metadata.setdefault("description", content.strip())
            return
        if tag == "title":
            self._in_title = True
        if tag in VOID_TAGS:
            if tag == "br":
                self.buffer.append(" ")
            return
        classes = f"{attributes.get('class', '')} {attributes.get('id', '')} {attributes.get('role', '')}"
        skip = self._skipping or tag in SKIP_TAGS
        noisy = self._noisy or tag in NOISE_TAGS or (
            tag in ("div", "section", "ul", "ol") and _is_noise(classes))
        if tag in BLOCK_TAGS or noisy != self._noisy:
            self._flush()
        self.stack.append((tag, skip, noisy))
        if tag == "article":
            self.in_article += 1
        elif tag == "main" or attributes.get("role") == "main":
            self.in_main += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if tag in VOID_TAGS:
            return
        # Pop to the matching tag (tolerates unclosed elements).
        for depth in range(len(self.stack) - 1, -1, -1):
            if self.stack[depth][0] == tag:
                was_noisy = self._noisy
                for open_tag, _, _ in self.stack[depth:]:
                    if open_tag == "article":
                        self.in_article -= 1
                    elif open_tag == "main":
                        self.in_main = max(0, self.in_main - 1)
                if was_noisy != (bool(self.stack[:depth]) and self.stack[depth - 1][2]):
                    self._flush()  # don't merge text across a noisy/clean boundary
                del self.stack[depth:]
                break
        if tag in BLOCK_TAGS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self._skipping:
            self.buffer.append(data)

    def close(self) -> None:
        super().close()
        self._flush()
