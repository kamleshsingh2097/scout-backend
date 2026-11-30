"""
Abstract Base Classes (Phase 2 cloud-swap contracts).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable


class BaseEmbedder(ABC):
    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single user search query."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documentation chunks."""


class BaseVectorStore(ABC):
    @abstractmethod
    def load(self) -> None:
        """Load persisted index and metadata for this portal."""

    @abstractmethod
    def save(self) -> None:
        """Persist index and metadata for this portal."""

    @abstractmethod
    def sync_portal_docs(self) -> dict[str, int]:
        """Incrementally add, update, and prune portal documents."""


class BaseRetriever(ABC):
    @abstractmethod
    def search(self, query: str, k: int = 4, mode: str | None = None) -> list[dict[str, Any]]:
        """Run hybrid retrieval scoped strictly to one portal."""

    @abstractmethod
    def filter_relevant(self, results: list[dict[str, Any]], mode: str | None = None) -> list[dict[str, Any]]:
        """Apply relevance gate to prevent hallucinations."""


class BaseLLMClient(ABC):
    @abstractmethod
    async def generate_answer(
        self,
        retriever: BaseRetriever,
        portal_id: str,
        history: list[dict[str, str]],
        question: str,
        static_root: Any = None,
        on_status: Callable[[str], None] | None = None,
        last_topic: str = "",
        chat_summary: str = "",
        state_text: str = "",
    ) -> Any:
        """Generate a grounded answer with server-built citations and token usage."""

    def generate_json_sync(
        self, prompt: str, system_instruction: str, portal_id: str = ""
    ) -> tuple[str, str]:
        """One-shot JSON generation used for starter questions. Returns (text, model_used)."""
        raise NotImplementedError("This LLM provider does not support starter-question generation.")

    async def count_tokens(self, text: str) -> int:
        """Token count of `text` using the provider's own counting API."""
        raise NotImplementedError("This LLM provider has no token counting API wired in.")

    async def summarize(
        self, existing_summary: str, messages_text: str, max_words: int, portal_id: str = ""
    ) -> str:
        """Merge messages into a rolling conversation summary (empty messages_text = just compress)."""
        raise NotImplementedError("This LLM provider does not support conversation summaries.")
