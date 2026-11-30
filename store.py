"""
Strictly isolated per-portal FAISS + BM25 storage and RRF hybrid retriever.
Each portal persists its own files under: data/indexes/<portal>/
  - faiss.index
  - chunks.json
  - .index-manifest.json
"""

from __future__ import annotations

import functools
import json
import threading
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from config import ALLOWED_PORTALS, settings
from embedder import LocalEmbedder
from hybrid import BM25Index, reciprocal_rank_fusion
from interfaces import BaseEmbedder, BaseRetriever, BaseVectorStore
from logger_config import get_logger
from mdx_loader import LoadedDoc, load_portal_docs

logger = get_logger(__name__)


def index_text(record: dict[str, Any]) -> str:
    head = ". ".join(p for p in (record.get("title", ""), record.get("section", "")) if p)
    return f"{head}\n{record['text']}" if head else record["text"]


def _locked(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


class PortalStore(BaseVectorStore, BaseRetriever):
    """Isolated FAISS + BM25 index for a SINGLE portal."""

    def __init__(
        self,
        portal_id: str,
        embedder: BaseEmbedder,
        indexes_dir: Path | None = None,
        docs_root: Path | None = None,
    ) -> None:
        if portal_id not in ALLOWED_PORTALS:
            raise ValueError(f"Invalid portal_id: {portal_id}")

        self.portal_id = portal_id
        self.embedder = embedder
        self.model_name = getattr(embedder, "model_name", "unknown")
        self.docs_root = Path(docs_root or (settings.DOCUSAURUS_DIR / "docs"))
        self.storage_dir = Path(indexes_dir or settings.INDEXES_DIR) / portal_id
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.faiss_file = self.storage_dir / "faiss.index"
        self.chunks_file = self.storage_dir / "chunks.json"
        self.manifest_file = self.storage_dir / ".index-manifest.json"

        self.index: faiss.IndexFlatL2 | None = None
        self.records: list[dict[str, Any]] = []
        self.manifest: dict[str, dict[str, Any]] = {}  # doc_name -> {"hash", "title", "chunks"}
        self.bm25 = BM25Index()
        self._lock = threading.RLock()

        self.load()

    def load(self) -> None:
        if self.chunks_file.exists():
            try:
                self.records = json.loads(self.chunks_file.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.error("[%s] Failed to load chunks.json: %s", self.portal_id, exc)
                self.records = []

        if self.manifest_file.exists():
            try:
                self.manifest = json.loads(self.manifest_file.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.error("[%s] Failed to load manifest: %s", self.portal_id, exc)
                self.manifest = {}

        if self.faiss_file.exists():
            try:
                self.index = faiss.read_index(str(self.faiss_file))
            except Exception as exc:
                logger.error("[%s] Failed to load faiss.index: %s", self.portal_id, exc)
                self.index = None

        if self.index is not None and self.index.ntotal != len(self.records):
            logger.error(
                "[%s] FAISS vectors (%d) != chunks (%d). Resetting index for clean sync.",
                self.portal_id,
                self.index.ntotal,
                len(self.records),
            )
            self.index = None
            self.records = []
            self.manifest = {}

        self._rebuild_bm25()

    def save(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_file.write_text(json.dumps(self.records, indent=2), encoding="utf-8")
        self.manifest_file.write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")
        if self.index is not None:
            faiss.write_index(self.index, str(self.faiss_file))
        logger.info(
            "[%s] Saved %d chunks to %s",
            self.portal_id,
            len(self.records),
            self.storage_dir,
        )

    def _rebuild_bm25(self) -> None:
        self.bm25 = BM25Index()
        for record in self.records:
            self.bm25.add(index_text(record))

    def _add_loaded_doc(self, doc: LoadedDoc) -> int:
        new_records: list[dict[str, Any]] = []
        for idx, chunk in enumerate(doc.chunks, start=1):
            new_records.append({
                "document": doc.name,
                "chunk_index": idx,
                "portal": self.portal_id,
                "title": doc.title,
                "section": chunk.get("section", ""),
                "url": chunk.get("url", ""),
                "category": doc.category,
                "images": doc.images,
                "text": chunk["text"],
            })

        if not new_records:
            return 0

        vectors = self.embedder.embed_documents([index_text(r) for r in new_records])
        if self.index is None:
            self.index = faiss.IndexFlatL2(len(vectors[0]))
        self.index.add(np.array(vectors, dtype="float32"))

        for record in new_records:
            self.records.append(record)
            self.bm25.add(index_text(record))

        self.manifest[doc.name] = {
            "hash": doc.content_hash,
            "title": doc.title,
            "chunks": len(new_records),
            "model": self.model_name,
        }
        return len(new_records)

    def _remove_documents(self, doc_names: set[str]) -> None:
        if not doc_names:
            return
        keep_indices = [i for i, r in enumerate(self.records) if r["document"] not in doc_names]

        if self.index is not None:
            if keep_indices:
                all_vectors = self.index.reconstruct_n(0, self.index.ntotal)
                rebuilt_index = faiss.IndexFlatL2(self.index.d)
                rebuilt_index.add(np.ascontiguousarray(all_vectors[keep_indices], dtype="float32"))
                self.index = rebuilt_index
            else:
                # Nothing kept: next add creates a fresh index (allows a new embedding dimension).
                self.index = None

        self.records = [self.records[i] for i in keep_indices]
        for name in doc_names:
            self.manifest.pop(name, None)
        self._rebuild_bm25()

    @_locked
    def sync_portal_docs(self) -> dict[str, int]:
        found = load_portal_docs(
            docs_root=self.docs_root,
            portal=self.portal_id,
            chunk_size=settings.CHUNK_WORDS,
        )

        existing_names = set(self.manifest.keys())
        removed = existing_names - set(found.keys())
        added = {n for n in found if n not in existing_names}
        updated = {
            n for n in found
            if n in existing_names and (
                self.manifest[n].get("hash") != found[n].content_hash
                or self.manifest[n].get("model") != self.model_name
            )
        }

        self._remove_documents(removed | updated)
        for name in sorted(added | updated):
            self._add_loaded_doc(found[name])

        if removed or added or updated:
            self.save()

        summary = {
            "added": len(added),
            "updated": len(updated),
            "removed": len(removed),
            "unchanged": len(found) - len(added) - len(updated),
            "total_documents": len(self.manifest),
            "total_chunks": len(self.records),
        }
        logger.info("[%s] Sync summary: %s", self.portal_id, summary)
        return summary

    def _distance_to(self, position: int, query_vector: np.ndarray) -> float:
        vector = np.asarray(self.index.reconstruct(int(position)), dtype="float32")
        return float(np.sum((vector - query_vector) ** 2))

    @_locked
    def search(self, query: str, k: int = 4, mode: str | None = None) -> list[dict[str, Any]]:
        active_mode = (mode or settings.RETRIEVAL_MODE).lower()
        if self.index is None or not self.records:
            return []

        k = min(k, len(self.records))
        if k <= 0:
            return []

        candidate_count = max(settings.CANDIDATES, k * 4)
        query_vector = np.array(self.embedder.embed_query(query), dtype="float32")

        # 1. Dense FAISS search
        k_search = min(candidate_count, self.index.ntotal)
        distances, positions = self.index.search(query_vector.reshape(1, -1), k_search)
        vector_hits = [
            (int(pos), float(dist))
            for dist, pos in zip(distances[0], positions[0])
            if int(pos) >= 0
        ]

        # 2. Sparse BM25 search
        bm25_top, bm25_all = self.bm25.search(query, candidate_count)

        # 3. Reciprocal Rank Fusion
        rankings: dict[str, list[int]] = {}
        if active_mode != "bm25":
            rankings["vector"] = [pos for pos, _ in vector_hits]
        if active_mode != "vector":
            rankings["bm25"] = [pos for pos, _ in bm25_top]

        fused = reciprocal_rank_fusion(
            rankings,
            k=settings.RRF_K,
            weights={"vector": settings.VECTOR_WEIGHT, "bm25": settings.BM25_WEIGHT},
        )[:k]

        vector_dist = dict(vector_hits)
        vector_rank = {pos: r for r, (pos, _) in enumerate(vector_hits, start=1)}
        bm25_rank = {pos: r for r, (pos, _) in enumerate(bm25_top, start=1)}

        results: list[dict[str, Any]] = []
        for pos, rrf_score in fused:
            distance = vector_dist.get(pos)
            if distance is None:
                distance = self._distance_to(pos, query_vector)
            results.append(dict(
                self.records[pos],
                distance=round(distance, 3),
                bm25_score=round(bm25_all.get(pos, 0.0), 3),
                rrf_score=round(rrf_score, 5),
                retrieved_by=[
                    name
                    for name, ranks in (("vector", vector_rank), ("bm25", bm25_rank))
                    if name in rankings and pos in ranks
                ],
            ))
        return results

    def filter_relevant(
        self,
        results: list[dict[str, Any]],
        mode: str | None = None,
    ) -> list[dict[str, Any]]:
        active_mode = (mode or settings.RETRIEVAL_MODE).lower()

        def is_relevant(item: dict[str, Any]) -> bool:
            close_vector = item["distance"] <= settings.REFUSAL_DISTANCE
            strong_keyword = item["bm25_score"] >= settings.BM25_MIN_SCORE
            if active_mode == "vector":
                return close_vector
            if active_mode == "bm25":
                return strong_keyword
            return close_vector or strong_keyword

        return [item for item in results if is_relevant(item)]


class PortalRegistry:
    """Holds strictly isolated PortalStore instances keyed by portal_id."""

    def __init__(self, embedder: BaseEmbedder | None = None) -> None:
        self.embedder = embedder or LocalEmbedder()
        self.static_root = settings.DOCUSAURUS_DIR / "static"
        self.stores: dict[str, PortalStore] = {
            portal_id: PortalStore(portal_id=portal_id, embedder=self.embedder)
            for portal_id in ALLOWED_PORTALS
        }

    def get_store(self, portal_id: str) -> PortalStore:
        if portal_id not in self.stores:
            raise ValueError(f"Unknown portal_id: {portal_id}")
        return self.stores[portal_id]

    def sync_all(self, portal_id: str | None = None) -> dict[str, dict[str, int]]:
        targets = [portal_id] if portal_id else list(ALLOWED_PORTALS)
        return {pid: self.get_store(pid).sync_portal_docs() for pid in targets}