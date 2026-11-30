"""
Local SentenceTransformer embedder implementing BaseEmbedder.
Lazy-loaded so importing this module does not block startup or offline tests.
"""

from __future__ import annotations

import threading
from sentence_transformers import SentenceTransformer

from config import settings
from interfaces import BaseEmbedder
from logger_config import get_logger

logger = get_logger(__name__)

# BGE models perform best when queries include this short instruction prefix.
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class LocalEmbedder(BaseEmbedder):
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self._model: SentenceTransformer | None = None
        self._lock = threading.Lock()

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    logger.info("Loading local embedding model: %s", self.model_name)
                    self._model = SentenceTransformer(self.model_name)
                    logger.info("Embedding model loaded successfully.")
        return self._model

    def embed_query(self, text: str) -> list[float]:
        model = self._get_model()
        query_text = (
            f"{_BGE_QUERY_PREFIX}{text}"
            if "bge" in self.model_name.lower()
            else text
        )
        vector = model.encode(query_text, normalize_embeddings=True)
        return vector.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(list(texts), normalize_embeddings=True, batch_size=32)
        return vectors.tolist()