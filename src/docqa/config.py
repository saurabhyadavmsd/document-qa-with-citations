"""All tunable settings in one place. The defaults come from the experiments in evals/."""

import os
from dataclasses import dataclass, field

REFUSAL = "I don't know. The uploaded documents don't contain enough evidence to answer this."


@dataclass(frozen=True)
class Settings:
    chunk_tokens: int = 500
    overlap_ratio: float = 0.15
    top_k: int = 5
    hybrid: bool = True  # combine vector search with BM25 keyword search
    # Refuse when the best cosine similarity is below this value.
    min_score: float = field(
        default_factory=lambda: float(os.environ.get("DOCQA_MIN_SCORE", "0.33"))
    )
    model: str = field(default_factory=lambda: os.environ.get("DOCQA_MODEL", "claude-opus-5-6"))

    @property
    def overlap_tokens(self) -> int:
        return int(self.chunk_tokens * self.overlap_ratio)
