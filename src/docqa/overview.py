"""Broad requests such as "explain this paper" or "what is hyde.pdf about?".

Similarity search cannot serve them: no passage resembles the words "explain paper". So the
app recognises these requests and reads the parts that sum a document up instead.
"""

import re
from difflib import get_close_matches

from .ingest import Chunk, Page
from .store import Hit

# Words that ask for an overview.
REQUEST = set(
    "explain explains explained explaining explanation summarize summarise summarized summarised "
    "summarizing summarising summary summaries overview overviews describe description about "
    "outline gist tldr discuss introduce introduction conclusion conclusions conclude finding "
    "findings contribution contributions takeaway takeaways highlights topic topics idea ideas "
    "purpose goal understand recap abstract points".split()
)
# Words for the documents themselves.
DOCUMENT = set(
    "paper papers document documents doc docs pdf pdfs file files article articles text texts "
    "report reports study studies research publication publications thesis book contract letter "
    "content contents upload uploads".split()
)
# Words that do not change what is asked.
FILLER = set(
    "a an the this that these those it its them they their there here my our your i we you u me us "
    "of in on for to from with by at as and or also is are was were be do does did has have can "
    "could would will should shall may please pls plz kindly just now hi hello hey ok thanks "
    "give tell show write get provide make create want need like know let help read see "
    "what whats which how who why say says said mean means going "
    "all each every both any one ones two three four five several individual individually "
    "separate separately respectively per full whole entire complete uploaded loaded attached "
    "given provided above following first second last "
    "short brief briefly quick quickly simple simply easy basic plain english language words word "
    "sentence sentences line lines bullet paragraph way terms term detail details detailed depth "
    "main major key central core important overall general generally basically point "
    "something anything everything more some bit little".split()
)
KNOWN = REQUEST | DOCUMENT | FILLER
EXCERPT_CHARS = 2500

HEADING = r"(?:\b(?:\d{1,2}|[IVX]{1,5})\.?\s+)"
ABSTRACT = re.compile(r"\b(?:ABSTRACT|Abstract)\b[\s:.—–-]*")
CONCLUSION = re.compile(
    HEADING + r"(?:(?:DISCUSSION|Discussion|SUMMARY|Summary) (?:AND|and|&) )?"
    r"(?:CONCLUSIONS?|Conclusions?|CONCLUDING REMARKS|Concluding [Rr]emarks)\b"
    r"(?: (?:AND|and|&) (?:FUTURE|Future|LIMITATIONS|Limitations)"
    r"(?: (?:WORK|Work|DIRECTIONS|Directions))?)?"
    r"[\s:.]*"
)
ABSTRACT_END = re.compile(
    r"\b(?:INDEX TERMS|Index Terms|KEYWORDS|Keywords|Key words)\b|"
    + HEADING
    + r"(?:INTRODUCTION|Introduction)\b"
)
CONCLUSION_END = re.compile(
    r"\b(?:REFERENCES|References|ACKNOWLEDGE?MENTS?|Acknowledge?ments?|APPENDIX|Appendix)\b"
)
# Printed on the page, but not part of what the paper says.
PAGE_NOTE = re.compile(
    r"\A\s*Published as a conference paper at [A-Z][A-Za-z]+ \d{4}\s*"
    r"|[∗*†‡]\s?(?:Equal contribution|Corresponding author)\b[^.]*\."
)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", re.sub(r"['’]", "", text.lower()))


def _known_word(token: str) -> str:
    """Correct a small typo, such as "papper" or "sumarize". Other words stay as they are."""
    if token in KNOWN or len(token) < 5:
        return token
    return next(iter(get_close_matches(token, REQUEST | DOCUMENT, n=1, cutoff=0.85)), token)


def overview_files(question: str, titles: dict[str, str]) -> list[str]:
    """Files to sum up, or an empty list when this is an ordinary question.

    `titles` maps each file name to the title printed in the document. Every word must be in
    the lists above, or name a document by its file name or title. One other word, as in
    "explain the attention mechanism", makes it an ordinary question.
    """
    files = list(titles)
    names = {f: _tokens(f) for f in files}
    in_names = set().union(*names.values())
    tokens = [t if t in in_names else _known_word(t) for t in _tokens(question)]
    if not any(t in REQUEST for t in tokens):
        return []
    if rest := [t for t in tokens if t not in KNOWN]:
        if found := [f for f in files if set(rest) <= set(names[f])]:
            return found
        # A title word alone is not enough: "explain attention" may well be a real question,
        # but "explain the attention paper" is not.
        if any(t in DOCUMENT for t in tokens):
            return [f for f in files if set(rest) <= set(_tokens(titles[f]))]
        return []
    # "Explain the contract" means contract.pdf when there is such a file.
    named = [f for f in files if any(t in DOCUMENT - {"pdf"} and t in names[f] for t in tokens)]
    return named or files


def _excerpt(page: Page, start: int, end: re.Pattern) -> Hit:
    text = PAGE_NOTE.sub("", page.text[start:])
    if stop := end.search(text):
        text = text[: stop.start()]
    if len(text) > EXCERPT_CHARS:
        text = text[:EXCERPT_CHARS].rsplit(". ", 1)[0] + "."
    return Hit(Chunk(f"{page.file}:p{page.page}:overview{start}", page.file, page.page, text), 1.0)


def overview_excerpts(pages: list[Page], limit: int = 3) -> list[Hit]:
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
    excerpts = excerpts or [_excerpt(page, 0, CONCLUSION_END) for page in pages[:3]]
    return excerpts[:limit]
