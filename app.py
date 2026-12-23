"""Streamlit chat app. Start it with: streamlit run app.py"""

import os
import statistics
import sys
from pathlib import Path

import anthropic
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from scripts.download_samples import download_samples  # noqa: E402

from docqa.config import Settings  # noqa: E402
from docqa.embeddings import get_embedder  # noqa: E402
from docqa.generate import (  # noqa: E402
    ClaudeGenerator,
    ExtractiveGenerator,
    GenerationError,
    escape_markdown,
)
from docqa.ingest import UnreadablePDF  # noqa: E402
from docqa.pipeline import Answer, DocumentQA  # noqa: E402
from docqa.querylog import log_query  # noqa: E402

OVERVIEW = "Give me an overview of my documents"
SAMPLE_QUESTIONS = [
    "How many Wikipedia pages were selected to construct the WikiEval dataset?",
    "What accuracy does the T5-based retrieval evaluator reach on PopQA?",
    "How do I reset my router password?",
]

st.set_page_config(page_title="Document Q&A with Citations", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading the embedding model (first start only)…")
def load_embedder():
    return get_embedder()


def api_key() -> str | None:
    if key := os.environ.get("ANTHROPIC_API_KEY"):
        return key
    try:
        return st.secrets.get("ANTHROPIC_API_KEY")
    except FileNotFoundError:  # no secrets file: the normal, free setup
        return None


def add_document(name: str, data: bytes) -> None:
    try:
        pages, chunks = st.session_state.qa.add_pdf(data, name)
        st.session_state.documents[name] = {"pages": pages, "chunks": chunks}
    except UnreadablePDF as exc:
        st.session_state.failed[name] = str(exc)


def sync_uploads(files: list) -> None:
    """Make the index match the upload box: add new files, drop removed ones."""
    current = {f.file_id: f for f in files}
    for file_id, name in list(st.session_state.uploads.items()):
        if file_id not in current:
            del st.session_state.uploads[file_id]
            st.session_state.failed.pop(name, None)
            if st.session_state.documents.pop(name, None):
                st.session_state.qa.remove_pdf(name)
    for file_id, file in current.items():
        if file_id not in st.session_state.uploads:
            with st.spinner(f"Reading {file.name}…"):
                add_document(file.name, file.getvalue())
            st.session_state.uploads[file_id] = file.name


def with_title(text: str) -> str:
    """Show "Title (file)" in the headings of an overview."""
    for file, title in state.qa.titles.items():
        heading = f"**{escape_markdown(file)}**"
        if title:
            text = text.replace(heading, f"**{escape_markdown(title)}** ({escape_markdown(file)})")
    return text


def show_answer(answer: Answer) -> None:
    if answer.refused:
        st.warning(answer.text, icon="🤷")
        st.caption("Try naming a detail from the document, or ask: “Explain each document”.")
    else:
        st.markdown(with_title(answer.text) if answer.reason == "overview" else answer.text)
        st.markdown("**Sources**")
        pages: dict[tuple[str, int], list[str]] = {}
        for c in answer.citations:
            pages.setdefault((c.file, c.page), []).append(f"[{c.number}]")
        for (file, page), numbers in pages.items():
            title = state.qa.titles.get(file)
            suffix = f" · {escape_markdown(title)}" if title else ""
            st.markdown(f"{' '.join(numbers)} **{escape_markdown(file)}**, page {page}{suffix}")
    if answer.hits:
        label = "Passages used" if answer.reason == "overview" else "Retrieved chunks"
        with st.expander(f"{label} ({len(answer.hits)})"):
            for hit in answer.hits:
                score = "" if answer.reason == "overview" else f" · similarity {hit.score:.2f}"
                st.markdown(f"**{escape_markdown(hit.chunk.file)}**, page {hit.chunk.page}{score}")
                st.text(hit.chunk.text)
    cost = "cost unknown" if answer.cost_usd is None else f"${answer.cost_usd:.4f}"
    st.caption(
        f"Search {answer.retrieval_ms:.0f} ms · answer {answer.generation_ms:.0f} ms · {cost}"
    )


embedder = load_embedder()
state = st.session_state
if "qa" not in state:
    state.qa = DocumentQA(embedder, Settings())
    state.documents, state.failed, state.uploads = {}, {}, {}
    state.messages, state.log = [], []

with st.sidebar:
    st.header("Documents")
    sync_uploads(st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True))
    if st.button("Load 5 sample research papers", width="stretch"):
        with st.spinner("Downloading and indexing the papers…"):
            try:
                for path in download_samples():
                    if path.name not in state.documents:
                        add_document(path.name, path.read_bytes())
            except OSError:
                st.error("The sample papers could not be downloaded. Try again later.")
    for name, info in state.documents.items():
        st.markdown(
            f"✅ **{escape_markdown(name)}**  \n{info['pages']} pages, {info['chunks']} chunks"
        )
    for message in state.failed.values():
        st.error(message)

    key = api_key()
    st.header("Answers")
    if key:
        use_claude = st.toggle("Write answers with Claude (paid)", value=False)
    else:
        use_claude = False
    st.caption(
        "Claude writes the answer from the retrieved chunks."
        if use_claude
        else "Free mode: the app quotes the best matching sentences. No API key is used."
    )
    if state.log:
        st.header("This session")
        costs = [r["cost_usd"] or 0 for r in state.log]
        times = [r["retrieval_ms"] + r["generation_ms"] for r in state.log]
        left, right = st.columns(2)
        left.metric("Questions", len(state.log))
        right.metric("Refused", sum(r["refused"] for r in state.log))
        left.metric("Median time", f"{statistics.median(times):.0f} ms")
        right.metric("Total cost", f"${sum(costs):.4f}")

st.title("Document Q&A with Citations")
st.write(
    "Ask questions about your PDFs. Every answer names its file and page, and the app says "
    "“I don't know” when it finds no good evidence."
)

for message in state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(escape_markdown(message["content"]))
        else:
            show_answer(message["content"])

question = None
if not state.documents:
    st.info("Upload a PDF or load the sample papers in the sidebar to start.", icon="👈")
elif not state.messages:
    st.write("Try one of these:")
    examples = [OVERVIEW, *(SAMPLE_QUESTIONS if "rag.pdf" in state.documents else [])]
    for example in examples:
        if st.button(example):
            question = example

typed = st.chat_input("Ask a question about your documents", disabled=not state.documents)
question = (typed or question or "").strip()
if question:
    state.messages.append({"role": "user", "content": question})
    generator = (
        ClaudeGenerator(state.qa.settings.model, anthropic.Anthropic(api_key=key))
        if use_claude
        else ExtractiveGenerator(embedder)
    )
    try:
        with st.spinner("Searching your documents…"):
            answer = state.qa.ask(question, generator)
    except GenerationError as exc:
        state.messages.pop()
        st.error(str(exc))
    else:
        state.messages.append({"role": "assistant", "content": answer})
        state.log.append(log_query(answer))
        st.rerun()
