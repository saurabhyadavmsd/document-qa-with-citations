"""Puts the steps together and owns the refusal rule (step 6)."""

import time
from dataclasses import dataclass, field
from typing import Protocol

from .config import REFUSAL, Settings
from .embeddings import Embedder
from .generate import Citation, Draft
from .ingest import chunk_pages, extract_pages
from .store import Hit, VectorStore


class Generator(Protocol):
    model: str

    def generate(self, question: str, hits: list[Hit]) -> Draft: ...


@dataclass(frozen=True)
class Answer:
    text: str
    refused: bool
    reason: str  # "answered", "weak_retrieval", "model_refused" or "no_citation"
    citations: list[Citation] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = 0.0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0


class DocumentQA:
    def __init__(self, embedder: Embedder, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.embedder = embedder
        self.store = VectorStore(embedder)

    def add_pdf(self, data: bytes, file: str) -> tuple[int, int]:
        """Index one PDF and return (pages with text, chunks)."""
        pages = extract_pages(data, file)
        chunks = chunk_pages(
            pages,
            self.settings.chunk_tokens,
            self.settings.overlap_tokens,
            self.embedder.count_tokens,
        )
        self.store.remove_file(file)  # uploading a new version replaces the old one
        self.store.add(chunks)
        return len(pages), len(chunks)

    def ask(self, question: str, generator: Generator) -> Answer:
        start = time.perf_counter()
        hits = self.store.search(question, self.settings.top_k, self.settings.hybrid)
        retrieval_ms = (time.perf_counter() - start) * 1000

        # Rule 1: weak evidence. The model is not even called, so this costs nothing.
        if not hits or max(h.score for h in hits) < self.settings.min_score:
            return Answer(REFUSAL, True, "weak_retrieval", hits=hits, retrieval_ms=retrieval_ms)

        start = time.perf_counter()
        draft = generator.generate(question, hits)
        generation_ms = (time.perf_counter() - start) * 1000

        # Rule 2: the model read the chunks and found no answer in them.
        # Rule 3: the model answered but cited nothing, so nobody could check the answer.
        reason = "answered"
        if draft.text.startswith("I don't know"):
            reason = "model_refused"
        elif not draft.citations:
            reason = "no_citation"
        refused = reason != "answered"
        return Answer(
            text=REFUSAL if refused else draft.text,
            refused=refused,
            reason=reason,
            citations=[] if refused else draft.citations,
            hits=hits,
            model=draft.model,
            input_tokens=draft.input_tokens,
            output_tokens=draft.output_tokens,
            cost_usd=draft.cost_usd,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
        )
