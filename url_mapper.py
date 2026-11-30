"""
Maps a chunk's relative .mdx path, frontmatter, and section heading to its
clickable Docusaurus v3 URL.
"""

from __future__ import annotations

import re
from pathlib import Path

from config import settings

_SLUG_STRIP_RE = re.compile(r"[^\w\s-]")
_SLUG_SPACE_RE = re.compile(r"[\s_-]+")


def slugify_heading(heading: str) -> str:
    """Convert a Markdown heading into a Docusaurus/GitHub-style anchor slug."""
    if not heading:
        return ""
    leaf = heading.split(" > ")[-1].strip().lower()
    cleaned = _SLUG_STRIP_RE.sub("", leaf)
    return _SLUG_SPACE_RE.sub("-", cleaned).strip("-")


def build_docusaurus_url(
    portal: str,
    relative_path: str,
    section: str = "",
    frontmatter: dict | None = None,
    folder: str | None = None,
) -> str:
    """
    Example:
      portal="client", relative_path="client/user-guide/home.mdx", section="Page Features"
      -> "/client/user-guide/home#page-features"
    """
    frontmatter = frontmatter or {}
    # Explicit BASE_URL_<PORTAL> wins; otherwise the portal's docs folder name is the URL prefix
    base_url = (settings.PORTAL_BASE_URLS.get(portal) or f"/{folder or portal}").rstrip("/")

    # Respect explicit Docusaurus frontmatter `slug` if present
    custom_slug = str(frontmatter.get("slug", "")).strip()
    if custom_slug:
        page_path = custom_slug if custom_slug.startswith("/") else f"/{custom_slug}"
        full_url = f"{base_url}{page_path}"
    else:
        path_obj = Path(relative_path)
        parts = list(path_obj.parts)
        # Strip the leading portal folder (e.g., "client-documentation/user-guide/home.mdx" -> "user-guide/home")
        top_level = {portal.lower(), (folder or "").lower()} - {""}
        if parts and parts[0].lower() in top_level:
            parts = parts[1:]

        if parts:
            stem = Path(parts[-1]).stem
            # Use frontmatter `id` if it overrides a UUID filename
            doc_id = str(frontmatter.get("id", "")).strip()
            if doc_id and stem.lower() != "index":
                stem = doc_id
            if stem.lower() == "index":
                parts = parts[:-1]
            else:
                parts[-1] = stem

        route = "/".join(parts)
        full_url = f"{base_url}/{route}" if route else base_url

    anchor = slugify_heading(section)
    return f"{full_url}#{anchor}" if anchor else full_url