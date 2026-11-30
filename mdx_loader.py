"""
Markdown-aware MDX loader and chunker.
- Parses YAML frontmatter (id, title, description, slug).
- Splits by ## / ### headings.
- Protects fenced code blocks, Mermaid diagrams, and Markdown tables from mid-block splits.
- Computes SHA-256 content hashes for incremental manifest sync.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote
import yaml

from logger_config import get_logger
from url_mapper import build_docusaurus_url

logger = get_logger(__name__)

DOC_EXTENSIONS = (".mdx", ".md")
MIN_SECTION_WORDS = 25

FRONTMATTER_RE = re.compile(r"^\ufeff?---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)")
IMPORT_RE = re.compile(r"^\s*import\s+.*?;?\s*$")
IMAGE_RE = re.compile(r"!\[[^\]]*\]\(\s*([^)\s]+)[^)]*\)")
LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*```(\w*)")


@dataclass
class LoadedDoc:
    name: str  # path relative to docs/, forward slashes
    portal: str
    category: str
    title: str
    description: str
    images: list[str]
    chunks: list[dict]  # [{"text": ..., "section": ..., "url": ...}]
    content_hash: str
    meta: dict = field(default_factory=dict)


def parse_frontmatter(text: str) -> tuple[dict, str]:
    match = FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    try:
        parsed = yaml.safe_load(match.group(1))
        meta = parsed if isinstance(parsed, dict) else {}
    except yaml.YAMLError as exc:
        logger.warning("Failed to parse YAML frontmatter: %s", exc)
        meta = {}
    return meta, text[match.end():]


def _clean_inline(line: str) -> str:
    line = IMAGE_RE.sub("", line)
    line = LINK_RE.sub(r"\1", line)
    line = re.sub(r"<[^>\n]+>", " ", line)
    line = line.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    line = re.sub(r"\\([{}<>\[\]])", r"\1", line)
    return line.strip()


def _split_into_atomic_blocks(lines: list[str]) -> list[str]:
    """
    Group lines into atomic blocks so fenced code blocks, Mermaid diagrams,
    and Markdown tables are NEVER split in half.
    """
    blocks: list[str] = []
    buffer: list[str] = []
    in_fence = False
    in_table = False

    def flush_buffer() -> None:
        if buffer:
            joined = "\n".join(buffer).strip()
            if joined:
                blocks.append(joined)
            buffer.clear()

    for raw in lines:
        stripped = raw.strip()

        if FENCE_RE.match(raw):
            if not in_fence:
                flush_buffer()
                in_fence = True
                in_table = False
                buffer.append(raw)
            else:
                buffer.append(raw)
                flush_buffer()
                in_fence = False
            continue

        if in_fence:
            buffer.append(raw)
            continue

        if IMPORT_RE.match(raw) or stripped.startswith(":::"):
            continue

        if stripped.startswith("|"):
            if not in_table:
                flush_buffer()
                in_table = True
            buffer.append(stripped)
            continue

        if in_table:
            flush_buffer()
            in_table = False

        if not stripped:
            flush_buffer()
            continue

        cleaned = _clean_inline(stripped)
        if cleaned:
            buffer.append(cleaned)

    flush_buffer()
    return blocks


def _split_sections(body: str) -> list[tuple[str, list[str]]]:
    """Split MDX body by headings, preserving atomic blocks inside each section."""
    sections: list[tuple[str, list[str]]] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    current_path = ""
    in_fence = False

    def flush() -> None:
        blocks = _split_into_atomic_blocks(current_lines)
        if blocks:
            sections.append((current_path, blocks))
        current_lines.clear()

    for raw in body.splitlines():
        if FENCE_RE.match(raw):
            in_fence = not in_fence
            current_lines.append(raw)
            continue

        if not in_fence:
            heading = HEADING_RE.match(raw)
            if heading:
                flush()
                level = len(heading.group(1))
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, _clean_inline(heading.group(2))))
                current_path = " > ".join(text for _, text in heading_stack if text)
                continue

        current_lines.append(raw)

    flush()
    return sections


def _pack_blocks(blocks: list[str], chunk_size: int) -> list[str]:
    """
    Pack atomic blocks into chunks up to `chunk_size` words without ever
    splitting a code block, Mermaid diagram, or table mid-block.
    """
    chunks: list[str] = []
    current_blocks: list[str] = []
    current_words = 0

    for block in blocks:
        block_words = len(block.split())
        if current_blocks and (current_words + block_words > chunk_size):
            chunks.append("\n\n".join(current_blocks))
            current_blocks = [block]
            current_words = block_words
        else:
            current_blocks.append(block)
            current_words += block_words

    if current_blocks:
        chunks.append("\n\n".join(current_blocks))

    return chunks


def _prettify(stem: str) -> str:
    return stem.replace("-", " ").replace("_", " ").strip().title() or "Untitled"


def parse_document(
    name: str,
    raw_text: str,
    chunk_size: int,
    portal: str | None = None,
) -> LoadedDoc:
    parts = Path(name).parts
    folder = parts[0] if len(parts) > 1 else None
    category = "/".join(parts[1:-1]) if len(parts) > 1 else ""
    # The portal id is passed in by the loader; the folder name may differ from it
    doc_portal = (portal or (folder or "")).strip().lower()

    meta, body = parse_frontmatter(raw_text)
    images = list(dict.fromkeys(IMAGE_RE.findall(body)))
    sections = _split_sections(body)

    title = str(meta.get("title") or "").strip()
    if not title:
        h1 = re.search(r"^#\s+(.+)$", body, flags=re.MULTILINE)
        title = _clean_inline(h1.group(1)) if h1 else _prettify(Path(name).stem)

    # Merge tiny sections into the previous section
    merged_sections: list[tuple[str, list[str]]] = []
    for sec_path, blocks in sections:
        total_words = sum(len(b.split()) for b in blocks)
        if merged_sections and total_words < MIN_SECTION_WORDS:
            leaf = sec_path.split(" > ")[-1] if sec_path else ""
            prefix = f"{leaf}: " if leaf else ""
            merged_sections[-1][1].append(prefix + "\n".join(blocks))
        else:
            merged_sections.append((sec_path, blocks))

    chunks: list[dict] = []
    for sec_path, blocks in merged_sections:
        url = build_docusaurus_url(
            portal=doc_portal,
            relative_path=Path(name).as_posix(),
            section=sec_path,
            frontmatter=meta,
            folder=folder,
        )
        for text_chunk in _pack_blocks(blocks, chunk_size):
            chunks.append({
                "text": text_chunk,
                "section": sec_path,
                "url": url,
            })

    digest = hashlib.sha256(
        f"{chunk_size}|{MIN_SECTION_WORDS}|{doc_portal}|".encode()
        + raw_text.encode("utf-8")
    ).hexdigest()

    return LoadedDoc(
        name=Path(name).as_posix(),
        portal=doc_portal,
        category=category,
        title=title,
        description=str(meta.get("description", "")),
        images=images,
        chunks=chunks,
        content_hash=digest,
        meta=meta,
    )


def resolve_portal_folder(docs_root: Path, portal: str) -> str:
    """
    Folder (under docs/) that holds a portal's docs: the configured name, e.g.
    govcon360-system-documentation, or the older docs/<portal>/ layout if that is what exists.
    """
    from config import settings

    configured = settings.PORTAL_DOC_FOLDERS.get(portal, portal)
    if (Path(docs_root) / configured).is_dir():
        return configured
    if (Path(docs_root) / portal).is_dir():
        return portal
    return configured


def load_portal_docs(
    docs_root: Path,
    portal: str,
    chunk_size: int,
) -> dict[str, LoadedDoc]:
    """Scan ONLY the portal's own docs folder (all sub-folders) for strict 1-to-1 portal isolation."""
    docs: dict[str, LoadedDoc] = {}
    portal_dir = Path(docs_root) / resolve_portal_folder(docs_root, portal)
    if not portal_dir.is_dir():
        logger.warning("Portal docs folder not found: %s", portal_dir)
        return docs

    for path in sorted(portal_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in DOC_EXTENSIONS:
            continue
        rel = path.relative_to(docs_root)
        if any(p.startswith((".", "_")) for p in rel.parts):
            continue
        try:
            raw = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("Skipping unreadable doc %s: %s", path, exc)
            continue

        doc = parse_document(rel.as_posix(), raw, chunk_size, portal=portal)
        if doc.chunks:
            docs[doc.name] = doc

    return docs


def resolve_image_urls(
    images: list[str],
    static_root: Path | None,
    mount: str = "/static",
) -> list[str]:
    urls: list[str] = []
    root = Path(static_root).resolve() if static_root else None
    for src in images:
        if src.startswith(("http://", "https://")):
            urls.append(src)
            continue
        if not src.startswith("/") or root is None:
            continue
        candidate = (root / unquote(src).lstrip("/")).resolve()
        if root in candidate.parents and candidate.is_file():
            urls.append(mount.rstrip("/") + src)
    return urls