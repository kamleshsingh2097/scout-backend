"""
Keyword (BM25) search and Reciprocal Rank Fusion (RRF).

No third-party dependencies: BM25 is implemented here so the project does not
need a new pip package.

HOW THE PIECES FIT
------------------
    question ──► vector search (FAISS)  ──► ranked list A ─┐
             └─► keyword search (BM25)  ──► ranked list B ─┴─► RRF ──► one fused ranking

* Vector search is good at meaning  ("how do I sign in" ~ "login steps").
* BM25 is good at exact words       (field names, IDs, "CAGE", "/api/v1/sites").
* RRF merges the two ranked lists using ONLY the rank positions, so the two
  very different score scales (L2 distance vs BM25 score) never have to be
  compared or normalised.
"""

from __future__ import annotations

import heapq
import math
import re
from collections import Counter

# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Small stop-word list. Words this common carry almost no ranking signal.
_STOPWORDS = frozenset(
    """a an and are as at be but by can could do does did for from had has have how i if in into is it
    its me my of on or our so than that the their them then there these they this to us was we were
    what when where which who why will with would you your""".split()
)


def _stem(token: str) -> str:
    """
    Very small, conservative suffix stripper so that "notifications" matches
    "notification" and "signing" matches "sign". It does not have to be linguistically
    perfect, it only has to behave the same way for documents and queries.
    """
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """lowercase -> split on non-alphanumerics -> drop stop-words -> stem."""
    return [_stem(t) for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOPWORDS]


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------
class BM25Index:
    """
    Okapi BM25 over an append-only list of documents.

    Document ids are the positions 0..N-1 in the order they were added. That is
    deliberately the SAME numbering FAISS uses for vectors, so position `i`
    in this index and position `i` in the FAISS index are the same chunk.

        score(q, d) = sum over query terms t of
                      idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * len(d) / avg_len))

        idf(t)      = ln(1 + (N - n_t + 0.5) / (n_t + 0.5))      (always >= 0)
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.postings: dict[str, dict[int, int]] = {}  # term -> {doc_id: term frequency}
        self.doc_len: list[int] = []
        self.total_len = 0

    def __len__(self) -> int:
        return len(self.doc_len)

    def add(self, text: str) -> int:
        """Index one document and return its id (its position)."""
        tokens = tokenize(text)
        doc_id = len(self.doc_len)
        self.doc_len.append(len(tokens))
        self.total_len += len(tokens)
        for term, tf in Counter(tokens).items():
            self.postings.setdefault(term, {})[doc_id] = tf
        return doc_id

    def scores(self, query: str, allowed: set[int] | None = None) -> dict[int, float]:
        """BM25 score of every document that shares at least one term with the query."""
        n_docs = len(self.doc_len)
        if n_docs == 0:
            return {}
        avg_len = (self.total_len / n_docs) or 1.0
        out: dict[int, float] = {}
        for term in set(tokenize(query)):
            posting = self.postings.get(term)
            if not posting:
                continue
            n_t = len(posting)
            idf = math.log(1.0 + (n_docs - n_t + 0.5) / (n_t + 0.5))
            for doc_id, tf in posting.items():
                if allowed is not None and doc_id not in allowed:
                    continue
                norm = 1.0 - self.b + self.b * self.doc_len[doc_id] / avg_len
                out[doc_id] = out.get(doc_id, 0.0) + idf * tf * (self.k1 + 1.0) / (tf + self.k1 * norm)
        return out

    def search(
        self, query: str, k: int, allowed: set[int] | None = None
    ) -> tuple[list[tuple[int, float]], dict[int, float]]:
        """
        Returns (top_k, all_scores).
        top_k      = [(doc_id, score), ...] best first.
        all_scores = score of every matching doc, so callers can look up the BM25
                     score of a chunk that was found by the *other* retriever.
        """
        all_scores = self.scores(query, allowed)
        top = heapq.nlargest(k, all_scores.items(), key=lambda kv: (kv[1], -kv[0]))
        return top, all_scores


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------
def reciprocal_rank_fusion(
    rankings: dict[str, list[int]],
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[tuple[int, float]]:
    """
    Merge several ranked lists into one.

        RRF(d) = sum over retrievers r of  weight_r / (k + rank_r(d))      rank starts at 1

    A document that appears near the top of BOTH lists beats one that is first in only a single list.
    A document missing from a list simply gets no contribution from it.

    k=60 is the value from the original RRF paper (Cormack et al., 2009). A larger k
    flattens the difference between rank 1 and rank 5, a smaller k rewards the very top ranks more.

    Returns [(doc_id, rrf_score), ...] best first. Ties are broken by doc id so the output is deterministic.
    """
    weights = weights or {}
    fused: dict[int, float] = {}
    for name, ranked_ids in rankings.items():
        weight = weights.get(name, 1.0)
        for rank, doc_id in enumerate(ranked_ids, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + weight / (k + rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
