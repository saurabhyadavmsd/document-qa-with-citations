"""Step 3 and the retrieval half of step 4: Chroma vector search plus BM25 keyword search."""

import re
import threading
import uuid
import weakref
from dataclasses import dataclass
from functools import lru_cache

import chromadb
import numpy as np
from chromadb.api import ClientAPI
from chromadb.config import Settings as ChromaSettings
from rank_bm25 import BM25Okapi

from .embeddings import Embedder
from .ingest import Chunk

RRF_K = 60  # the usual constant for reciprocal rank fusion
CANDIDATES = 30  # how many chunks each search contributes to the fusion

STOPWORDS = set(
    "a an and are as at be by can do does for from has have how in is it its many much of on or "
    "that the their there these this to was were what when where which who why will with".split()
)


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower()) if w not in STOPWORDS]


def fuse[T](*rankings: list[T]) -> list[T]:
    """Reciprocal rank fusion: what both rankings like moves to the top."""
    fused: dict[T, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1 / (RRF_K + rank)
    return sorted(fused, key=fused.get, reverse=True)


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cosine similarity, higher is better


_client_lock = threading.Lock()


def get_client() -> ClientAPI:
    """Return the one Chroma client of this process.

    Creating Chroma clients is not thread-safe: when two chat sessions open at the same
    moment, one of them can crash. So a single client is created, one thread at a time.
    """
    with _client_lock:
        return _create_client()


@lru_cache(maxsize=1)
def _create_client() -> ClientAPI:
    return chromadb.EphemeralClient(ChromaSettings(anonymized_telemetry=False))


class VectorStore:
    """One private in-memory collection. Uploaded documents are never written to disk."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self._client = get_client()
        self._name = f"docs-{uuid.uuid4().hex}"
        self._collection = self._client.create_collection(
            self._name,
            configuration={"hnsw": {"space": "cosine", "ef_search": 200}},
            embedding_function=None,
        )
        # Chroma keeps collections in memory for the whole process, so free this one when
        # the chat session that owns it ends.
        weakref.finalize(self, self._client.delete_collection, self._name).atexit = False
        self._chunks: dict[str, Chunk] = {}
        self._bm25: BM25Okapi | None = None

    def __len__(self) -> int:
        return self._collection.count()

    def add(self, chunks: list[Chunk], batch: int = 256) -> None:
        for start in range(0, len(chunks), batch):
            part = chunks[start : start + batch]
            self._collection.upsert(
                ids=[c.id for c in part],
                documents=[c.text for c in part],
                metadatas=[{"file": c.file, "page": c.page} for c in part],
                embeddings=self.embedder.embed([c.text for c in part]),
            )
        self._refresh_keywords()

    def remove_file(self, file: str) -> None:
        self._collection.delete(where={"file": file})
        self._refresh_keywords()

    def _refresh_keywords(self) -> None:
        rows = self._collection.get(include=["documents", "metadatas"])
        self._chunks = {
            id_: Chunk(id_, meta["file"], meta["page"], text)
            for id_, text, meta in zip(
                rows["ids"], rows["documents"], rows["metadatas"], strict=True
            )
        }
        corpus = [words(c.text) or ["_"] for c in self._chunks.values()]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, question: str, k: int, hybrid: bool = True) -> list[Hit]:
        """Return the k best chunks. Every score is a cosine similarity, in both modes."""
        if not len(self):
            return []
        query = self.embedder.embed([question])
        n = min(max(k, CANDIDATES), len(self))
        found = self._collection.query(query_embeddings=query, n_results=n, include=["distances"])
        scores = {
            id_: 1 - distance
            for id_, distance in zip(found["ids"][0], found["distances"][0], strict=True)
        }
        ranking = found["ids"][0]
        if hybrid:
            ranking = fuse(ranking, self._keyword_ranking(question))
        top = ranking[:k]

        # Chunks that only the keyword search found still need a cosine similarity.
        if missing := [id_ for id_ in top if id_ not in scores]:
            rows = self._collection.get(ids=missing, include=["embeddings"])
            for id_, vector in zip(rows["ids"], rows["embeddings"], strict=True):
                scores[id_] = float(np.dot(vector, query[0]))
        return [Hit(self._chunks[id_], scores[id_]) for id_ in top]

    def _keyword_ranking(self, question: str) -> list[str]:
        ids = list(self._chunks)
        scores = self._bm25.get_scores(words(question))
        order = np.argsort(-scores, kind="stable")[:CANDIDATES]
        return [ids[i] for i in order if scores[i] > 0]
