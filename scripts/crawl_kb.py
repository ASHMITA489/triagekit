"""Crawl a workspace's remote KB sources into local Markdown snapshots, then index them.

Examples:
    python -m scripts.crawl_kb --workspace vendor_zendesk
    python -m scripts.crawl_kb --workspace vendor_zendesk --max-pages 20 --no-index

robots.txt is checked for every request, with a delay between requests (--delay). The
snapshot is written to workspaces/<ws>/kb_snapshot/ and is not committed.
"""

from __future__ import annotations

import argparse
import logging

from app.ingestion.web import Fetcher, crawl_site, write_snapshot, zendesk_help_center
from app.workspace import KBSource, WorkspaceConfig, load_workspace


def crawl_source(ws: WorkspaceConfig, source: KBSource, fetcher: Fetcher, max_pages: int) -> int:
    if source.type == "zendesk_help_center":
        articles = zendesk_help_center(
            source.value, fetcher, source.locale, source.section_ids, max_pages
        )
    else:
        articles = crawl_site(source.value, fetcher, max_pages)
    if not articles:
        raise RuntimeError(f"no articles fetched from {source.value}; snapshot left unchanged")
    return write_snapshot(ws.snapshot_dir(source), articles)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--max-pages", type=int, help="override each source's max_pages")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    ap.add_argument("--no-index", action="store_true", help="only write the snapshot")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    ws = load_workspace(args.workspace)
    remote = [s for s in ws.kb.sources if s.is_remote]
    if not remote:
        print(f"{ws.name}: no remote KB sources")
        return 0
    fetcher = Fetcher(delay_s=args.delay)
    for source in remote:
        n = crawl_source(ws, source, fetcher, args.max_pages or source.max_pages)
        print(f"{source.value}: {n} articles -> {ws.snapshot_dir(source)}")

    if not args.no_index:
        from scripts.ingest_kb import main as ingest

        return ingest(["--workspace", ws.name])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
