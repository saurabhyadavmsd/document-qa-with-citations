"""Step 1 and 2: PDF -> page text -> overlapping chunks that remember file and page."""

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter


class UnreadablePDF(ValueError):
    """The file is not a PDF we can take text from."""


@dataclass(frozen=True)
class Page:
    file: str
    page: int  # 1-based, as shown in a PDF viewer
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    file: str
    page: int
    text: str


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)  # turns ligatures such as "ﬁ" into "fi"
    text = re.sub(r"(\w)-\n(?=[a-z])", r"\1", text)  # re-joins words split at a line end
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)  # single newline = wrapped line
    return re.sub(r"\n{2,}", "\n\n", text).strip()


def page_text(page: pymupdf.Page) -> str:
    """Plain text, with superscript numbers marked: footnote 5 after "2022" reads "2022^5"."""
    lines = []
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block["lines"]:
            text = ""
            for span in line["spans"]:
                superscript = span["flags"] & pymupdf.TEXT_FONT_SUPERSCRIPT
                marked = superscript and text.strip() and span["text"].strip().isdigit()
                text += "^" + span["text"] if marked else span["text"]
            lines.append(text)
    return "\n".join(lines)


def extract_title(data: bytes) -> str:
    """The largest horizontal text on the first page, or "" when there is no clear title."""
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        blocks = doc[0].get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]
    lines = [
        (
            round(max(span["size"] for span in line["spans"])),
            "".join(s["text"] for s in line["spans"]),
        )
        for block in blocks
        for line in block["lines"]
        if line["dir"][0] > 0.99  # arXiv prints its stamp sideways in the margin
    ]
    lines = [(size, text) for size, text in lines if text.strip()]
    if len({size for size, _ in lines}) < 2:
        return ""  # everything has the same size
    largest = max(size for size, _ in lines)
    text = "\n".join(text.strip() for size, text in lines if size == largest)
    text = re.sub(r"(?<=[A-Z])-\n(?=[A-Z]{2})|(?<=[a-z])-\n(?=[a-z])", "", text)
    title = " ".join(unicodedata.normalize("NFKC", text).split())
    return title if 3 <= len(title) <= 200 else ""


def extract_pages(data: bytes, file: str) -> list[Page]:
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise UnreadablePDF(f"{file} could not be opened as a PDF.") from exc
    with doc:
        if doc.needs_pass:
            raise UnreadablePDF(f"{file} is password protected.")
        pages = []
        for number, page in enumerate(doc, start=1):
            text = clean_text(page_text(page))
            if text:
                pages.append(Page(file, number, text))
    if not pages:
        raise UnreadablePDF(f"{file} has no text layer (it may be a scan that needs OCR).")
    return pages


def chunk_pages(
    pages: list[Page], chunk_tokens: int, overlap_tokens: int, count_tokens: Callable[[str], int]
) -> list[Chunk]:
    """Split each page on its own, so that every chunk belongs to exactly one page.

    A passage that runs over a page break is cut there. That is the price of page
    citations that are always exact.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_tokens,
        chunk_overlap=overlap_tokens,
        length_function=count_tokens,
        separators=["\n\n", ". ", " ", ""],
        keep_separator="end",
    )
    return [
        Chunk(f"{p.file}:p{p.page}:c{i}", p.file, p.page, text)
        for p in pages
        for i, text in enumerate(splitter.split_text(p.text))
    ]
