"""Fetch public help-center content into a local Markdown snapshot.

Two remote KB source types, both polite (robots.txt checked for every URL, a delay between
requests, ``Retry-After`` honoured on 429):

- ``zendesk_help_center``: any Zendesk-hosted help center through its public Help Center API
  (``/api/v2/help_center/<locale>/sections/<id>/articles.json``), filtered by section. More
  reliable than scraping themed HTML, and returns only published, public articles.
- ``url``: a breadth-first crawl of HTML pages under a start URL (same host, same path prefix).

Crawling is an explicit step (``python -m scripts.crawl_kb``) that writes one Markdown file per
article to ``workspaces/<ws>/kb_snapshot/<source>/``. Indexing then reads the snapshot, so
reindexing and evals never touch the network and stay reproducible. Snapshots of third-party
content are not committed (see .gitignore).
"""

from __future__ import annotations

import logging
import re
import time
import unicodedata
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx

from app.ingestion.html_to_md import html_to_markdown

log = logging.getLogger(__name__)

USER_AGENT = "TriageKitBot/0.1 (+https://github.com/ASHMITA489/triagekit)"
SOURCE_PREFIX = "<!-- source: "


class RobotsDisallowed(Exception):
    pass


@dataclass
class Article:
    doc_id: str  # file stem, also the chunk id prefix: short, readable, safe to cite
    url: str
    title: str
    markdown: str  # body only; the title becomes the H1 when written


def slugify(text: str, max_len: int = 60) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].rstrip("-") or "article"


def unique_ids(articles: list[Article]) -> list[Article]:
    seen: dict[str, int] = {}
    for a in articles:
        n = seen.get(a.doc_id, 0)
        seen[a.doc_id] = n + 1
        if n:
            a.doc_id = f"{a.doc_id}-{n + 1}"
    return articles


class Fetcher:
    """GET with robots.txt checks, a minimum delay between requests and 429 backoff."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        delay_s: float = 1.0,
        max_retries: int = 3,
        sleep=time.sleep,
    ) -> None:
        self.client = client or httpx.Client(
            headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True
        )
        self.delay_s = delay_s
        self.max_retries = max_retries
        self._sleep = sleep
        self._robots: dict[str, RobotFileParser] = {}
        self._last = 0.0

    def _wait(self) -> None:
        gap = self.delay_s - (time.monotonic() - self._last)
        if gap > 0:
            self._sleep(gap)
        self._last = time.monotonic()

    def allowed(self, url: str) -> bool:
        parts = urlparse(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            rp = RobotFileParser()
            self._wait()
            r = self.client.get(f"{origin}/robots.txt")
            if r.status_code in (401, 403):
                rp.disallow_all = True
            elif r.status_code >= 400:
                rp.allow_all = True  # no robots.txt: everything allowed
            else:
                rp.parse(r.text.splitlines())
            self._robots[origin] = rp
        return self._robots[origin].can_fetch(USER_AGENT, url)

    def get(self, url: str) -> httpx.Response:
        if not self.allowed(url):
            raise RobotsDisallowed(url)
        for attempt in range(self.max_retries + 1):
            self._wait()
            r = self.client.get(url)
            if r.status_code != 429 or attempt == self.max_retries:
                r.raise_for_status()
                return r
            retry = r.headers.get("Retry-After", "")
            self._sleep(min(float(retry) if retry.isdigit() else 2.0 ** attempt, 60.0))
        raise AssertionError("unreachable")


# --- Zendesk Help Center API ---


def zendesk_help_center(
    base_url: str,
    fetcher: Fetcher,
    locale: str = "en-us",
    section_ids: list[int] | None = None,
    max_articles: int = 500,
) -> list[Article]:
    """Published public articles from the given sections (all sections if none given)."""
    base = base_url.rstrip("/")
    roots = (
        [f"{base}/api/v2/help_center/{locale}/sections/{sid}/articles.json" for sid in section_ids]
        if section_ids
        else [f"{base}/api/v2/help_center/{locale}/articles.json"]
    )
    articles: list[Article] = []
    seen: set[int] = set()
    for root in roots:
        url: str | None = f"{root}?per_page=100&sort_by=position"
        while url and len(articles) < max_articles:
            data = fetcher.get(url).json()
            for a in data.get("articles", []):
                if a["id"] in seen or a.get("draft") or a.get("user_segment_id") is not None:
                    continue
                seen.add(a["id"])
                body = html_to_markdown(a.get("body") or "")
                if body:
                    articles.append(
                        Article(slugify(a["title"]), a["html_url"], a["title"].strip(), body)
                    )
                if len(articles) >= max_articles:
                    break
            url = data.get("next_page")
    return unique_ids(articles)


# --- generic HTML crawl ---


class _PageParser(HTMLParser):
    """Collects links, the <title>, the first <h1> and the inner HTML of <main>/<article>."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[str] = []
        self.title = ""
        self.h1 = ""
        self._in: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)
        elif tag in ("title", "h1") and not getattr(self, tag):
            self._in = tag

    def handle_endtag(self, tag: str) -> None:
        if tag == self._in:
            self._in = None

    def handle_data(self, data: str) -> None:
        if self._in == "title":
            self.title += data
        elif self._in == "h1":
            self.h1 += data


_MAIN = re.compile(r"<(main|article)\b[^>]*>(.*)</\1>", re.IGNORECASE | re.DOTALL)
_H1_BLOCK = re.compile(r"<h1\b[^>]*>.*?</h1>", re.IGNORECASE | re.DOTALL)


def crawl_site(start_url: str, fetcher: Fetcher, max_pages: int = 200) -> list[Article]:
    """Breadth-first crawl of HTML pages on the start URL's host, under its path prefix."""
    start = urldefrag(start_url)[0]
    host, prefix = urlparse(start).netloc, urlparse(start).path.rstrip("/")
    queue, seen = deque([start]), {start}
    articles: list[Article] = []
    fetched = 0
    while queue and fetched < max_pages:
        url = queue.popleft()
        try:
            r = fetcher.get(url)
        except RobotsDisallowed:
            log.info("robots.txt disallows %s", url)
            continue
        except httpx.HTTPError as e:
            log.warning("skipping %s: %s", url, e)
            continue
        fetched += 1
        if "html" not in r.headers.get("content-type", ""):
            continue
        page = _PageParser()
        page.feed(r.text)
        for href in page.links:
            link = urldefrag(urljoin(url, href))[0]
            p = urlparse(link)
            if p.scheme in ("http", "https") and p.netloc == host and link not in seen \
                    and p.path.startswith(prefix):
                seen.add(link)
                queue.append(link)
        m = _MAIN.search(r.text)
        content = _H1_BLOCK.sub("", m.group(2) if m else r.text, count=1)
        body = html_to_markdown(content)
        title = (page.h1 or page.title).strip()
        if title and len(body.split()) >= 30:  # skip index and navigation pages
            slug = slugify(urlparse(url).path.rsplit("/", 1)[-1] or title)
            articles.append(Article(slug, url, title, body))
    return unique_ids(articles)


# --- snapshot on disk ---


def write_snapshot(directory: Path, articles: list[Article]) -> int:
    """Replace the snapshot: one Markdown file per article, source URL on the first line."""
    directory.mkdir(parents=True, exist_ok=True)
    for old in directory.glob("*.md"):
        old.unlink()
    for a in articles:
        text = f"{SOURCE_PREFIX}{a.url} -->\n# {a.title}\n\n{a.markdown}\n"
        (directory / f"{a.doc_id}.md").write_text(text, encoding="utf-8")
    return len(articles)


def read_snapshot(directory: Path) -> Iterator[tuple[str, str, str]]:
    """(doc_id, source_url, markdown) per article, sorted by file name."""
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        first, _, rest = text.partition("\n")
        if first.startswith(SOURCE_PREFIX):
            yield path.stem, first[len(SOURCE_PREFIX):].removesuffix("-->").strip(), rest
        else:
            yield path.stem, path.name, text
