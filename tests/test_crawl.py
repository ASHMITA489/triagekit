import json

import httpx
import pytest

from app.ingestion.html_to_md import html_to_markdown
from app.ingestion.kb_loader import load_kb
from app.ingestion.web import (
    Article,
    Fetcher,
    RobotsDisallowed,
    crawl_site,
    read_snapshot,
    slugify,
    write_snapshot,
    zendesk_help_center,
)
from app.workspace import WorkspaceConfig

RUBRIC = {"urgent": "a", "high": "b", "medium": "c", "low": "d"}


def fetcher_for(routes: dict[str, httpx.Response | dict | str], log: list[str] | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if log is not None:
            log.append(url)
        resp = routes.get(url)
        if resp is None:
            return httpx.Response(404)
        if isinstance(resp, dict):
            return httpx.Response(200, json=resp)
        if isinstance(resp, str):
            return httpx.Response(200, text=resp, headers={"content-type": "text/html"})
        return resp

    return Fetcher(httpx.Client(transport=httpx.MockTransport(handler)), delay_s=0,
                   sleep=lambda s: None)


def test_html_to_markdown_keeps_sections_lists_and_drops_noise():
    html = """<h2>Question</h2><p>How do I   reset?</p><script>var x=1</script>
    <h3>Steps</h3><ul><li>Open <a href="/x">Admin</a></li><li></li><li>Click reset</li></ul>
    <table><tr><th>Plan</th><th>Price</th></tr><tr><td>Team</td><td>$19</td></tr></table>
    <nav>Home</nav><h2></h2><p>Done&nbsp;&amp; dusted</p>"""
    md = html_to_markdown(html)
    assert md.splitlines()[0] == "## Question"
    assert "How do I reset?" in md and "### Steps" in md
    assert "- Open Admin\n- Click reset" in md
    assert "Plan | Price" in md and "Team | $19" in md
    assert "var x" not in md and "Home" not in md
    assert "Done\xa0& dusted" in md or "Done & dusted" in md


def test_slugify():
    assert slugify("Can I get a refund? [Video]") == "can-i-get-a-refund-video"
    assert slugify("Ünïcode — title") == "unicode-title"
    assert len(slugify("x" * 200)) == 60


def test_fetcher_respects_robots_txt():
    f = fetcher_for({
        "https://hc.example/robots.txt": httpx.Response(
            200, text="User-agent: *\nDisallow: /private"),
        "https://hc.example/public": "<p>ok</p>",
    })
    assert f.get("https://hc.example/public").status_code == 200
    with pytest.raises(RobotsDisallowed):
        f.get("https://hc.example/private/page")


def test_fetcher_retries_on_429():
    calls = []
    responses = iter([httpx.Response(429, headers={"Retry-After": "1"}), httpx.Response(200)])

    def handler(request):
        calls.append(str(request.url))
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return next(responses)

    slept = []
    f = Fetcher(httpx.Client(transport=httpx.MockTransport(handler)), delay_s=0,
                sleep=slept.append)
    assert f.get("https://hc.example/a").status_code == 200
    assert 1.0 in slept


def zd_article(i, title, **extra):
    return {"id": i, "title": title, "html_url": f"https://hc.example/hc/en-us/articles/{i}",
            "body": f"<h2>Question</h2><p>{title}?</p><h2>Answer</h2><p>Do this.</p>",
            "draft": False, "user_segment_id": None, **extra}


def test_zendesk_help_center_paginates_and_filters():
    base = "https://hc.example/api/v2/help_center/en-us/sections"
    page2 = f"{base}/1/articles.json?page=2&per_page=100"
    f = fetcher_for({
        "https://hc.example/robots.txt": httpx.Response(200, text="User-agent: *\nAllow: /"),
        f"{base}/1/articles.json?per_page=100&sort_by=position": {
            "articles": [
                zd_article(1, "Reset password"),
                zd_article(2, "Draft one", draft=True),
                zd_article(3, "Agents only", user_segment_id=99),
            ],
            "next_page": page2,
        },
        page2: {"articles": [zd_article(4, "Reset password")], "next_page": None},
        f"{base}/2/articles.json?per_page=100&sort_by=position": {
            "articles": [zd_article(1, "Reset password"), zd_article(5, "Invoices")],
            "next_page": None,
        },
    })
    arts = zendesk_help_center("https://hc.example/", f, section_ids=[1, 2])
    assert [a.doc_id for a in arts] == ["reset-password", "reset-password-2", "invoices"]
    assert arts[0].url.endswith("/articles/1") and arts[0].markdown.startswith("## Question")

    limited = zendesk_help_center("https://hc.example", f, section_ids=[1, 2], max_articles=1)
    assert len(limited) == 1


def test_crawl_site_stays_on_prefix_and_skips_disallowed():
    words = " ".join(["word"] * 40)
    log: list[str] = []
    f = fetcher_for({
        "https://hc.example/robots.txt": httpx.Response(
            200, text="User-agent: *\nDisallow: /help/search"),
        "https://hc.example/help": '<a href="/help/a">A</a><a href="/help/search?q=x">S</a>'
                                   '<a href="/blog/b">B</a><a href="https://other.example/help">O</a>',
        "https://hc.example/help/a": f"<title>A | Site</title><nav>menu</nav><main><h1>Article A"
                                     f"</h1><h2>Intro</h2><p>{words}</p></main>"
                                     '<a href="/help/a#top">self</a>',
    }, log)
    arts = crawl_site("https://hc.example/help", f, max_pages=10)
    assert [(a.doc_id, a.title) for a in arts] == [("a", "Article A")]  # index page too short
    assert arts[0].markdown.startswith("## Intro") and "menu" not in arts[0].markdown
    assert not any("/blog" in u or "other.example" in u or "search" in u for u in log)


def test_snapshot_round_trip_into_load_kb(tmp_path):
    ws = WorkspaceConfig(
        name="vendor_x", categories=["A", "B"], priority_rubric=RUBRIC,
        kb={"sources": [{"type": "zendesk_help_center", "value": "https://hc.example",
                         "section_ids": [1]}]},
    )
    ws.root = tmp_path
    with pytest.raises(FileNotFoundError, match="crawl_kb"):
        load_kb(ws)

    src = ws.kb.sources[0]
    assert ws.snapshot_dir(src) == tmp_path / "kb_snapshot" / "hc-example-en-us"
    write_snapshot(ws.snapshot_dir(src), [
        Article("reset-password", "https://hc.example/a/1", "Reset password",
                "## Question\n\nHow?\n\n## Answer\n\nClick reset."),
    ])
    assert list(read_snapshot(ws.snapshot_dir(src)))[0][1] == "https://hc.example/a/1"
    chunks = load_kb(ws)
    assert [c.chunk_id for c in chunks] == ["reset-password#0", "reset-password#1"]
    assert chunks[1].source == "https://hc.example/a/1" and chunks[1].heading == "Answer"
    assert chunks[1].title == "Reset password"


def test_vendor_zendesk_workspace_loads():
    from app.workspace import load_workspace

    ws = load_workspace("vendor_zendesk")
    src = ws.kb.sources[0]
    assert src.type == "zendesk_help_center" and len(src.section_ids) == 15
    assert "Spam / ignore" in ws.skip_draft_categories
    json.dumps(ws.model_dump(mode="json"))  # API can serialise it
