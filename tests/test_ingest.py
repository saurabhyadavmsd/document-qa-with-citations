import pymupdf
import pytest

from docqa.ingest import Page, UnreadablePDF, chunk_pages, clean_text, extract_pages


def test_pages_keep_file_and_real_page_number(make_pdf):
    pages = extract_pages(make_pdf("First page.", "", "Third page."), "a.pdf")
    assert [(p.file, p.page, p.text) for p in pages] == [
        ("a.pdf", 1, "First page."),
        ("a.pdf", 3, "Third page."),
    ]


def test_clean_text_repairs_pdf_artifacts():
    assert clean_text("The \ufb01nal embed-\nding is\nshort.") == "The final embedding is short."


def test_footnote_number_is_not_glued_to_the_word():
    with pymupdf.open() as doc:
        doc.new_page().insert_htmlbox(pymupdf.Rect(50, 50, 500, 200), "since 2022<sup>5</sup>.")
        assert extract_pages(doc.tobytes(), "a.pdf")[0].text == "since 2022^5."


@pytest.mark.parametrize("data", [b"not a pdf", b""])
def test_broken_file_gives_a_clear_error(data):
    with pytest.raises(UnreadablePDF):
        extract_pages(data, "bad.pdf")


def test_scan_without_text_gives_a_clear_error(make_pdf):
    with pytest.raises(UnreadablePDF, match="OCR"):
        extract_pages(make_pdf(""), "scan.pdf")


def test_chunks_respect_the_limit_overlap_and_never_cross_pages():
    def count(text):
        return len(text.split())

    text = " ".join(f"w{i}" for i in range(100))
    chunks = chunk_pages([Page("a.pdf", 1, text), Page("a.pdf", 2, "short")], 30, 6, count)
    first_page = [c for c in chunks if c.page == 1]
    assert all(count(c.text) <= 30 for c in chunks)
    assert set(first_page[0].text.split()) & set(first_page[1].text.split())
    assert {w for c in first_page for w in c.text.split()} == set(text.split())
    assert [c.text for c in chunks if c.page == 2] == ["short"]
    assert len({c.id for c in chunks}) == len(chunks)
