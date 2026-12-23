import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from docqa.embeddings import WINDOW_TOKENS
from docqa.ingest import Chunk
from docqa.store import VectorStore, fuse, words


def test_matches_the_reference_embedding(embedder):
    text = "Paris is the capital of France."
    reference = np.asarray(embedder._model([text])[0])
    assert embedder.embed([text])[0] @ reference > 0.999


def test_text_after_the_model_limit_still_counts(embedder):
    filler = "The weather report was calm and grey. " * 40
    assert embedder.count_tokens(filler) > WINDOW_TOKENS
    tail = "Penguins live in Antarctica and eat fish."
    question = embedder.embed(["What do penguins eat?"])[0]
    without, with_tail = embedder.embed([filler, filler + tail]) @ question
    assert with_tail > without + 0.05


def test_search_finds_removes_and_replaces(embedder):
    store = VectorStore(embedder)
    assert store.search("anything", 3) == []
    store.add(
        [
            Chunk("1", "zoo.pdf", 4, "Penguins eat fish and krill."),
            Chunk("2", "tax.pdf", 9, "Form XJ-900 must be filed before 31 May."),
        ]
    )
    best = store.search("What do penguins eat?", 1)[0]
    assert (best.chunk.file, best.chunk.page) == ("zoo.pdf", 4)
    assert best.score > 0.5
    store.remove_file("zoo.pdf")
    assert {h.chunk.file for h in store.search("What do penguins eat?", 3)} == {"tax.pdf"}


def test_two_stores_do_not_share_documents(embedder):
    one, two = VectorStore(embedder), VectorStore(embedder)
    one.add([Chunk("1", "private.pdf", 1, "Secret text.")])
    assert len(one) == 1
    assert two.search("secret", 5) == []


def test_sessions_can_start_at_the_same_moment():
    """Runs in a new process, because the crash only happened on the very first start."""
    code = """
import threading
from docqa.store import VectorStore
gate, stores = threading.Barrier(16), []
def start():
    gate.wait()
    stores.append(VectorStore(None))
threads = [threading.Thread(target=start) for _ in range(16)]
[t.start() for t in threads]
[t.join() for t in threads]
assert len(stores) == 16, len(stores)
"""
    src = Path(__file__).resolve().parents[1] / "src"
    env = {**os.environ, "PYTHONPATH": str(src)}
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=60)


def test_fusion_prefers_what_both_rankings_like():
    assert fuse(["a", "b", "c"], ["b", "d"])[0] == "b"


def test_words_keep_numbers_and_drop_stopwords():
    assert words("What is the temperature of 0.7?") == ["temperature", "0.7"]
