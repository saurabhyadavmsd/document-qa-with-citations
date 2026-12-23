import pymupdf
import pytest

from docqa.embeddings import get_embedder


@pytest.fixture(scope="session")
def embedder():
    return get_embedder()


@pytest.fixture
def make_pdf():
    def make(*pages: str) -> bytes:
        with pymupdf.open() as doc:
            for text in pages:
                page = doc.new_page()
                if text:
                    page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11)
            return doc.tobytes()

    return make
