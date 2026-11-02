"""Normalize raw ticket text: strip HTML, quoted reply chains and signatures.

Heuristic by design: it should remove obvious noise and never drop the whole message.
If stripping leaves nothing, the HTML-stripped text is returned instead.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

_HTML_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(\s[^>]*)?/?>")

_BLOCK_TAGS = {
    "address", "article", "br", "div", "footer", "h1", "h2", "h3", "h4", "h5", "h6",
    "header", "hr", "li", "ol", "p", "pre", "section", "table", "tr", "ul",
}
_SKIP_TAGS = {"head", "script", "style", "title", "blockquote"}
_QUOTE_CLASSES = {"gmail_quote", "yahoo_quoted", "moz-cite-prefix"}

_ON_WROTE = re.compile(r"^\s*on\b.{0,250}\bwrote:\s*$", re.IGNORECASE)
_ON_START = re.compile(r"^\s*on\s.{0,250}$", re.IGNORECASE)
_WROTE_END = re.compile(r"\bwrote:\s*$", re.IGNORECASE)
_DIVIDER = re.compile(
    r"^\s*-{2,}\s*(original message|forwarded message)\s*-{2,}\s*$", re.IGNORECASE
)
_HEADER_FROM = re.compile(r"^\s*from:\s+\S", re.IGNORECASE)
_HEADER_NEXT = re.compile(r"^\s*(sent|date|to|subject|cc):\s", re.IGNORECASE)
_SIG_DASHES = re.compile(r"^--\s?$")
_SENT_FROM = re.compile(r"^\s*sent from my\b", re.IGNORECASE)
_SIGN_OFF = re.compile(
    r"^\s*(thanks|thank you|many thanks|thanks again|best|best regards|kind regards|regards|"
    r"warm regards|cheers|sincerely|yours sincerely)\s*[,.!]*\s*$",
    re.IGNORECASE,
)
_SIGN_OFF_WINDOW = 6  # a sign-off only counts within the last N non-empty lines


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_tag: str | None = None
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skip_tag is not None:
            if tag == self._skip_tag:
                self._skip_depth += 1
            return
        classes = set((dict(attrs).get("class") or "").split())
        if tag in _SKIP_TAGS or (tag == "div" and classes & _QUOTE_CLASSES):
            self._skip_tag, self._skip_depth = tag, 1
            return
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self._skip_tag is not None:
            if tag == self._skip_tag:
                self._skip_depth -= 1
                if self._skip_depth == 0:
                    self._skip_tag = None
            return
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_tag is None:
            self.parts.append(data)


def looks_like_html(text: str) -> bool:
    return bool(_HTML_TAG.search(text))


def strip_html(text: str) -> str:
    parser = _TextExtractor()
    parser.feed(text)
    parser.close()
    return "".join(parser.parts)


def _clean_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _cut_reply_chain(lines: list[str]) -> list[str]:
    for i, line in enumerate(lines):
        if _ON_WROTE.match(line) or _DIVIDER.match(line):
            return lines[:i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if _ON_START.match(line) and _WROTE_END.search(nxt):
            return lines[:i]
        if _HEADER_FROM.match(line) and any(_HEADER_NEXT.match(n) for n in lines[i + 1 : i + 4]):
            return lines[:i]
    return lines


def _cut_signature(lines: list[str]) -> list[str]:
    for i, line in enumerate(lines):
        if _SIG_DASHES.match(line) or _SENT_FROM.match(line):
            lines = lines[:i]
            break
    nonempty = [i for i, line in enumerate(lines) if line.strip()]
    for i in nonempty[-_SIGN_OFF_WINDOW:]:
        if _SIGN_OFF.match(lines[i]) and i != nonempty[0]:
            return lines[:i]
    return lines


def normalize_text(text: str, *, is_html: bool | None = None) -> str:
    """Return the customer's own message as plain text."""
    if not text:
        return ""
    if is_html is None:
        is_html = looks_like_html(text)
    plain = _clean_whitespace(strip_html(text) if is_html else text)
    lines = plain.split("\n")
    lines = _cut_reply_chain(lines)
    lines = [line for line in lines if not line.lstrip().startswith(">")]
    lines = _cut_signature(lines)
    result = _clean_whitespace("\n".join(lines))
    return result or plain
