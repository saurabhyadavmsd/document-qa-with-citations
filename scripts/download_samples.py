"""Download the five open research papers that the evaluation uses.

The papers are not stored in this repository, because most of them are not licensed for
redistribution. They come from arXiv's public bucket on Google Cloud Storage.
"""

import sys
import urllib.request
from pathlib import Path

BASE = "https://storage.googleapis.com/arxiv-dataset/arxiv/arxiv/pdf"
SAMPLES = {
    "rag.pdf": "2005/2005.11401v4",
    "lost-in-the-middle.pdf": "2307/2307.03172v3",
    "hyde.pdf": "2212/2212.10496v1",
    "ragas.pdf": "2309/2309.15217v1",
    "crag.pdf": "2401/2401.15884v2",
}
SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"


def download_samples(folder: Path = SAMPLE_DIR) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, paper in SAMPLES.items():
        path = folder / name
        if not path.exists():
            with urllib.request.urlopen(f"{BASE}/{paper}.pdf", timeout=60) as response:
                path.write_bytes(response.read())
        paths.append(path)
    return paths


if __name__ == "__main__":
    for path in download_samples():
        print(path)
    sys.exit(0)
