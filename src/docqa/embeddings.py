"""Local embeddings: all-MiniLM-L6-v2 on ONNX. No API key, no cost, no data leaves the machine."""

from functools import lru_cache

import numpy as np
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from tokenizers import Tokenizer

# The model reads at most 256 tokens, two of which are the [CLS] and [SEP] markers.
WINDOW_TOKENS = 254


class Embedder:
    """MiniLM silently ignores everything after token 256.

    With 500-token chunks, half of the text would never be indexed. So a long text is
    cut into windows, each window is embedded, and the normalised mean is used.
    """

    def __init__(self) -> None:
        self._model = ONNXMiniLM_L6_V2()
        self._model._download_model_if_not_exists()
        folder = self._model.DOWNLOAD_PATH / self._model.EXTRACTED_FOLDER_NAME
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()

    def count_tokens(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def windows(self, text: str) -> list[str]:
        offsets = self._tokenizer.encode(text, add_special_tokens=False).offsets
        if len(offsets) <= WINDOW_TOKENS:
            return [text]
        groups = [offsets[i : i + WINDOW_TOKENS] for i in range(0, len(offsets), WINDOW_TOKENS)]
        return [text[group[0][0] : group[-1][1]] for group in groups]

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one unit-length vector per text."""
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        per_text = [self.windows(t) for t in texts]
        flat = self._encode([w for ws in per_text for w in ws])
        out, start = [], 0
        for ws in per_text:
            mean = flat[start : start + len(ws)].mean(axis=0)
            out.append(mean / np.linalg.norm(mean))
            start += len(ws)
        return np.stack(out)

    def _encode(self, windows: list[str], batch_size: int = 32) -> np.ndarray:
        """Run the ONNX model on batches of similar length.

        Chroma's own wrapper pads every input to 256 tokens, which makes single sentences
        many times slower than needed.
        """
        encoded = [self._tokenizer.encode(w).ids[: WINDOW_TOKENS + 2] for w in windows]
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        out = np.empty((len(encoded), 384), dtype=np.float32)
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            width = max(len(encoded[i]) for i in rows)
            ids = np.zeros((len(rows), width), dtype=np.int64)
            mask = np.zeros_like(ids)
            for row, i in enumerate(rows):
                ids[row, : len(encoded[i])] = encoded[i]
                mask[row, : len(encoded[i])] = 1
            hidden = self._model.model.run(
                None,
                {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)},
            )[0]
            weights = mask[..., None].astype(np.float32)
            pooled = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
            out[rows] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        return out


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()
