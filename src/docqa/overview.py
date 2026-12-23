"""Broad requests such as "explain this paper" or "what is hyde.pdf about?".

Similarity search cannot serve them: no passage resembles the words "explain paper". So the
app recognises these requests and reads the parts that sum a document up instead.
"""

import re

from .ingest import Chunk, Page
from .store import Hit

REQUEST = set(
    "explain summarize summarise summary overview describe about outline gist tldr discuss "
    "introduce conclusion conclusions findings finding contribution contributions "
    "takeaway takeaways topic idea ideas purpose".split()
)
FILLER = set(
    "a an the this that these those it its my of in on for to from me us you i is are was does do "
    "did can could would will please give tell show write get provide make what whats which how "
    "and all full whole entire uploaded attached above short brief briefly quick quickly simple "
    "simply terms detail details detailed main key central core overall general point points "
    "paper papers document documents doc docs pdf pdfs file files article articles text report "
    "reports study content contents research say says".split()
)
MAX_FILES = 5
EXCERPT_CHARS = 2500

HEADING = r"(?:\b(?:\d{1,2}|[IVX]{1,5})\.?\s+)"
ABSTRACT = re.compile(r"\b(?:ABSTRACT|Abstract)\b[\s:.—–-]*")
CONCLUSION = re.compile(
    HEADING + r"(?:(?:DISCUSSION|Discussion|SUMMARY|Summary) (?:AND|and|&) )?"
    r"(?:CONCLUSIONS?|Conclusions?|CONCLUDING REMARKS|Concluding [Rr]emarks)\b[\s:.]*"
)
ABSTRACT_END = re.compile(
    r"\b(?:INDEX TERMS|Index Terms|KEYWORDS|Keywords|Key words)\b|"
    + HEADING
    + r"(?:INTRODUCTION|Introduction)\b"
)
CONCLUSION_END = re.compile(
    r"\b(?:REFERENCES|References|ACKNOWLEDGE?MENTS?|Acknowledge?ments?|APPENDIX|Appendix)\b"
)


def overview_files(question: str, files: list[str]) -> list[str]:
    """Files to sum up, or an empty list when this is an ordinary question.

    Every word must be a request word, a filler word or part of a file name. One other word,
    as in "explain the attention mechanism", makes it an ordinary question.
    """
    tokens = re.findall(r"[a-z0-9]+", question.lower().replace("'", ""))
    if not any(t in REQUEST for t in tokens):
        return []
    rest = [t for t in tokens if t not in REQUEST | FILLER]
    if not rest:
        return files[:MAX_FILES]
    names = {f: set(re.findall(r"[a-z0-9]+", f.lower())) for f in files}
    return [f for f in files if all(t in names[f] for t in rest)][:MAX_FILES]


def _excerpt(page: Page, start: int, end: re.Pattern) -> Hit:
    text = page.text[start:]
    if stop := end.search(text):
        text = text[: stop.start()]
    if len(text) > EXCERPT_CHARS:
        text = text[:EXCERPT_CHARS].rsplit(". ", 1)[0] + "."
    return Hit(Chunk(f"{page.file}:p{page.page}:overview{start}", page.file, page.page, text), 1.0)


def overview_excerpts(pages: list[Page]) -> list[Hit]:
    """The abstract and the conclusion, or the opening pages when there are none."""
    excerpts = []
    for page in pages[:3]:
        if match := ABSTRACT.search(page.text):
            excerpts.append(_excerpt(page, match.end(), ABSTRACT_END))
            break
    for i, page in reversed(list(enumerate(pages))):
        if matches := list(CONCLUSION.finditer(page.text)):
            start = matches[-1].end()
            excerpts.append(_excerpt(page, start, CONCLUSION_END))
            if i + 1 < len(pages) and not CONCLUSION_END.search(page.text, start):
                excerpts.append(_excerpt(pages[i + 1], 0, CONCLUSION_END))
            break
    excerpts = [e for e in excerpts if len(e.chunk.text.split()) >= 5]
    return excerpts or [_excerpt(page, 0, CONCLUSION_END) for page in pages[:3]]
