"""Latency and cost per query, one JSON object per line.

The question and the answer are left out on purpose: they can contain private content.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

from .pipeline import Answer

LOG_PATH = Path(__file__).resolve().parents[2] / "logs" / "queries.jsonl"


def log_query(answer: Answer, path: Path = LOG_PATH) -> dict:
    record = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": answer.model,
        "outcome": answer.reason,
        "refused": answer.refused,
        # An overview does not search, so it has no similarity score.
        "top_score": None
        if answer.reason == "overview"
        else round(max((h.score for h in answer.hits), default=0.0), 3),
        "retrieval_ms": round(answer.retrieval_ms, 1),
        "generation_ms": round(answer.generation_ms, 1),
        "input_tokens": answer.input_tokens,
        "output_tokens": answer.output_tokens,
        "cost_usd": answer.cost_usd,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")
    return record
