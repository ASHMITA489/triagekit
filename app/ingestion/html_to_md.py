"""Convert help-center HTML to the Markdown subset the KB chunker understands.

Only structure that matters for retrieval and citations is kept: headings (``<h2>`` becomes a
``##`` section, so a crawled article chunks exactly like a hand-written one), paragraphs, list
items, table rows and code. Scripts, styles, navigation and images are dropped. Standard
library only, so crawling adds no dependencies.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

_SKIP = {"script", "style", "noscript", "nav", "header", "footer", "svg", "form", "button",
         "iframe", "template"}
_BLOCK = {"p", "div", "section", "article", "main", "blockquote", "table", "thead", "tbody",
          "ul", "ol", "dl", "figure", "figcaption", "details", "summary", "hr"}
_HEADING = {"h1": "#", "h2": "##", "h3": "###", "h4": "####", "h5": "####", "h6": "####"}


class _Converter(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._skip_depth = 0
        self._pre = 0

    def _newline(self, n: int = 2) -> None:
        self.out.append("\n" * n)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skip_depth or tag in _SKIP:
            if tag in _SKIP:
                self._skip_depth += 1
            return
        if tag in _HEADING:
            self._newline()
            self.out.append(_HEADING[tag] + " ")
        elif tag == "li":
            self._newline(1)
            self.out.append("- ")
        elif tag in ("tr", "dt"):
            self._newline(1)
        elif tag in ("td", "th"):
            self.out.append(" | ")
        elif tag == "br":
            self._newline(1)
        elif tag == "pre":
            self._pre += 1
            self._newline()
        elif tag in _BLOCK:
            self._newline()

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if tag in _HEADING or tag in _BLOCK:
            self._newline()
        elif tag == "pre":
            self._pre = max(0, self._pre - 1)
            self._newline()

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._pre:
            self.out.append(data)
        else:
            self.out.append(re.sub(r"\s+", " ", data))


def html_to_markdown(html: str) -> str:
    conv = _Converter()
    conv.feed(html)
    conv.close()
    lines = [line.strip() for line in "".join(conv.out).splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"^(#+) *$\n?", "", text, flags=re.MULTILINE)  # headings with no text
    text = re.sub(r"^- *$\n?", "", text, flags=re.MULTILINE)  # empty list items
    text = re.sub(r"^\|\s*", "", text, flags=re.MULTILINE)  # leading cell separator
    return re.sub(r"\n{3,}", "\n\n", text).strip()
