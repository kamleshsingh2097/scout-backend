"""
CLI incremental ingestion script.
Usage:
  python ingest.py --portal all
  python ingest.py --portal client
"""

from __future__ import annotations

import argparse
import json

from config import ALLOWED_PORTALS
from store import PortalRegistry
from suggestions import SuggestionService


def main() -> None:
    parser = argparse.ArgumentParser(description="Incrementally index Docusaurus MDX portals.")
    parser.add_argument(
        "--portal",
        choices=["all", *ALLOWED_PORTALS],
        default="all",
        help="Portal to index (default: all)",
    )
    args = parser.parse_args()

    registry = PortalRegistry()
    target = None if args.portal == "all" else args.portal
    summary = registry.sync_all(portal_id=target)

    # Rebuild starter questions for portals whose docs changed (needs GEMINI_API_KEY)
    try:
        from ai_client import create_llm_client

        statuses = SuggestionService(registry, create_llm_client()).refresh(summary.keys())
        for pid, status in statuses.items():
            summary[pid]["suggestions"] = status
    except Exception as exc:  # e.g. no API key: indexing still succeeded
        print(f"Starter questions skipped: {exc}")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()