import numpy as np
import pytest
from pydantic import ValidationError

from app.core.retrieval import HybridRetriever, build_retriever, retrieval_query, tokenize
from app.db.session import get_engine, session_factory
from app.embeddings.store import load_index, reindex
from app.ingestion.kb_loader import KBChunk, chunk_markdown, load_kb
from app.workspace import WorkspaceConfig, load_workspace
from tests.fakes import HashEmbedder

WS = load_workspace("demo_generic")

DOC = """# Refunds and billing

Intro paragraph about billing.

## Refund policy
Annual plans can be refunded within 30 days.

## Invoices
Download invoices from Settings.
"""


@pytest.fixture
def session():
    with session_factory(get_engine("sqlite://"))() as s:
        yield s


def _chunk(cid, text, title="T", heading="H"):
    return KBChunk(cid, f"{cid.split('#')[0]}.md", title, heading, text, int(cid.split("#")[1]))


# --- chunking ---


def test_chunk_markdown_sections():
    chunks = chunk_markdown("billing", "kb/billing.md", DOC, max_words=500)
    assert [c.chunk_id for c in chunks] == ["billing#0", "billing#1", "billing#2"]
    assert [c.heading for c in chunks] == ["", "Refund policy", "Invoices"]
    assert chunks[1].title == "Refunds and billing"
    assert chunks[1].label == "Refunds and billing — Refund policy"
    assert chunks[1].search_text.startswith("Refunds and billing — Refund policy\n")
    assert chunks[1].doc_id == "billing"


def test_long_section_split_at_paragraphs():
    paras = "\n\n".join(" ".join(["word"] * 40) for _ in range(5))
    chunks = chunk_markdown("d", "d.md", f"# T\n\n## Long\n{paras}", max_words=100)
    assert len(chunks) == 3  # 2 + 2 + 1 paragraphs of 40 words
    assert all(len(c.text.split()) <= 100 for c in chunks)
    assert all(c.heading == "Long" for c in chunks)


def test_title_fallback_without_h1():
    assert chunk_markdown("my-doc", "x.md", "Just text.", 500)[0].title == "My doc"


def test_content_hash_changes_with_text():
    a, b = _chunk("d#0", "one"), _chunk("d#0", "two")
    assert a.content_hash != b.content_hash
    assert a.content_hash == _chunk("d#0", "one").content_hash


def test_demo_kb_loads():
    chunks = load_kb(WS)
    assert len(chunks) > 40
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert {c.doc_id for c in chunks} >= {"billing-refunds", "api", "security"}
    assert all(c.source.startswith("kb/") for c in chunks)


def test_url_source_without_snapshot_points_to_crawl(tmp_path):
    ws = WorkspaceConfig.model_validate(
        WS.model_dump() | {"kb": {"sources": [{"type": "url", "value": "https://example.com"}]}}
    )
    ws.root = tmp_path
    with pytest.raises(FileNotFoundError, match="scripts.crawl_kb"):
        load_kb(ws)


def test_skip_draft_categories_must_exist():
    data = WS.model_dump()
    data["skip_draft_categories"] = ["Nope"]
    with pytest.raises(ValidationError):
        WorkspaceConfig.model_validate(data)


# --- store ---


def test_reindex_is_incremental(session):
    emb = HashEmbedder()
    chunks = [_chunk("a#0", "alpha text"), _chunk("b#0", "beta text")]
    s1 = reindex(session, "ws", chunks, emb)
    assert (s1.added, s1.updated, s1.unchanged, s1.removed) == (2, 0, 0, 0)

    s2 = reindex(session, "ws", chunks, emb)
    assert (s2.added, s2.updated, s2.unchanged, s2.removed) == (0, 0, 2, 0)
    assert len(emb.calls) == 1  # nothing re-embedded

    changed = [_chunk("a#0", "alpha CHANGED"), _chunk("c#0", "gamma")]
    s3 = reindex(session, "ws", changed, emb)
    assert (s3.added, s3.updated, s3.unchanged, s3.removed) == (1, 1, 0, 1)
    assert emb.calls[-1] == [c.search_text for c in changed]

    loaded, matrix = load_index(session, "ws")
    assert [c.chunk_id for c in loaded] == ["a#0", "c#0"]
    assert loaded[0].text == "alpha CHANGED"
    assert matrix.shape == (2, emb.dim)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0)


def test_reindex_reembeds_on_model_change(session):
    chunks = [_chunk("a#0", "alpha")]
    reindex(session, "ws", chunks, HashEmbedder(model_name="m1"))
    assert reindex(session, "ws", chunks, HashEmbedder(model_name="m2")).updated == 1


def test_workspaces_are_isolated(session):
    emb = HashEmbedder()
    reindex(session, "ws1", [_chunk("a#0", "alpha")], emb)
    reindex(session, "ws2", [_chunk("b#0", "beta")], emb)
    assert [c.chunk_id for c in load_index(session, "ws1")[0]] == ["a#0"]
    assert load_index(session, "empty")[0] == []


# --- hybrid search ---


def _retriever():
    chunks = [
        _chunk("refund#0", "Annual plans are refunded within 30 days of purchase.", "Refunds"),
        _chunk("invoice#0", "Download PDF invoices from Settings, Billing, Invoices.", "Invoices"),
        _chunk("api#0", "Each API key can make 5 requests per second.", "API rate limits"),
        _chunk("sso#0", "Enable Google single sign-on in Security settings.", "SSO"),
    ]
    emb = HashEmbedder()
    return HybridRetriever(chunks, emb.embed([c.search_text for c in chunks]), emb)


@pytest.mark.parametrize(
    "query, expected",
    [
        ("where do I download my invoices", "invoice#0"),
        ("api requests per second limit", "api#0"),
        ("can I get my annual plan refunded", "refund#0"),
    ],
)
def test_hybrid_search_ranks_relevant_chunk_first(query, expected):
    results = _retriever().search(query, top_k=2)
    assert len(results) == 2
    assert results[0].chunk.chunk_id == expected
    assert results[0].bm25_rank == 1
    assert results[0].score >= results[1].score


def test_search_edge_cases():
    r = _retriever()
    assert r.search("   ", 3) == []
    assert len(r.search("zzz qqq", 10)) == 4  # no keyword overlap: vector ranks only
    assert all(x.bm25_rank is None for x in r.search("zzz qqq", 4))
    emb = HashEmbedder()
    assert HybridRetriever([], np.zeros((0, 0)), emb).search("anything", 3) == []


def test_tokenize_drops_stopwords():
    assert tokenize("How do I reset MY password?") == ["reset", "password"]


def test_retrieval_query_prepends_category():
    assert retrieval_query("Feature request", "dark mode") == "Feature request\ndark mode"
    assert retrieval_query(None, "dark mode") == "dark mode"


def test_build_retriever_on_demo_kb(session):
    retriever, stats = build_retriever(WS, session, HashEmbedder())
    assert stats.added == len(retriever.chunks) > 40
    _, stats2 = build_retriever(WS, session, HashEmbedder())
    assert stats2.unchanged == len(retriever.chunks)
    top = retriever.search("How do I revoke an API key pushed to GitHub?", 4)
    assert "security" in {r.chunk.doc_id for r in top}
