"""Puts the steps together and owns the refusal rule (step 6)."""

import time
from dataclasses import dataclass, field
from typing import Protocol

from .config import REFUSAL, Settings
from .embeddings import Embedder
from .generate import Citation, Draft
from .ingest import Page, chunk_pages, extract_pages, extract_title
from .overview import overview_excerpts, overview_files
from .store import Hit, VectorStore


class Generator(Protocol):
    model: str

    def generate(self, question: str, hits: list[Hit]) -> Draft: ...

    def overview(self, question: str, hits: list[Hit]) -> Draft: ...


@dataclass(frozen=True)
class Answer:
    text: str
    refused: bool
    reason: str  # "answered", "overview", "weak_retrieval", "model_refused" or "no_citation"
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
        self.pages: dict[str, list[Page]] = {}
        self.titles: dict[str, str] = {}

    def add_pdf(self, data: bytes, file: str) -> tuple[int, int]:
        """Index one PDF and return (pages with text, chunks)."""
        pages = extract_pages(data, file)
        chunks = chunk_pages(
            pages,
            self.settings.chunk_tokens,
            self.settings.overlap_tokens,
            self.embedder.count_tokens,
        )
        self.remove_pdf(file)  # uploading a new version replaces the old one
        self.store.add(chunks)
        self.pages[file] = pages
        self.titles[file] = extract_title(data)
        return len(pages), len(chunks)

    def remove_pdf(self, file: str) -> None:
        self.store.remove_file(file)
        self.pages.pop(file, None)
        self.titles.pop(file, None)

    def ask(self, question: str, generator: Generator) -> Answer:
        start = time.perf_counter()
        files = overview_files(question, self.titles)
        if files:
            limit = 3 if len(files) == 1 else 2  # keeps an overview of many files short
            hits = [e for f in files for e in overview_excerpts(self.pages[f], limit)]
        else:
            hits = self.store.search(question, self.settings.top_k, self.settings.hybrid)
        retrieval_ms = (time.perf_counter() - start) * 1000

        # Rule 1: weak evidence. The model is not even called, so this costs nothing.
        if not hits or max(h.score for h in hits) < self.settings.min_score:
            return Answer(REFUSAL, True, "weak_retrieval", hits=hits, retrieval_ms=retrieval_ms)

        start = time.perf_counter()
        draft = (generator.overview if files else generator.generate)(question, hits)
        generation_ms = (time.perf_counter() - start) * 1000

        # Rule 2: the model read the chunks and found no answer in them.
        # Rule 3: the model answered but cited nothing, so nobody could check the answer.
        reason = answered = "overview" if files else "answered"
        if draft.text.startswith("I don't know"):
            reason = "model_refused"
        elif not draft.citations:
            reason = "no_citation"
        refused = reason != answered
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
