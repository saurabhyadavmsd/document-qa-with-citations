"""Shared pieces of the evaluation."""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.download_samples import download_samples  # noqa: E402

from docqa.config import Settings  # noqa: E402
from docqa.embeddings import get_embedder  # noqa: E402
from docqa.ingest import Chunk  # noqa: E402
from docqa.pipeline import DocumentQA  # noqa: E402

RESULTS = ROOT / "evals" / "results"


def load_questions() -> dict:
    return json.loads((ROOT / "evals" / "questions.json").read_text(encoding="utf-8"))


def squash(text: str) -> str:
    """Keep letters and digits only, so that spacing and hyphens never decide a match."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def has_evidence(chunk: Chunk, item: dict) -> bool:
    """A chunk is a hit when it is from the right file and holds a gold passage."""
    text = squash(chunk.text)
    return chunk.file == item["file"] and any(squash(e) in text for e in item["evidence"])


def is_correct(answer: str, item: dict) -> bool:
    """Every group needs at least one of its phrases in the answer."""
    text = squash(answer)
    return all(any(squash(p) in text for p in group) for group in item["answer_must_contain"])


def build(settings: Settings) -> DocumentQA:
    qa = DocumentQA(get_embedder(), settings)
    for path in download_samples():
        qa.add_pdf(path.read_bytes(), path.name)
    return qa


def save(name: str, data: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", "utf-8")
