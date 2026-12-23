import json
from pathlib import Path

import anthropic
import httpx2
import pytest

from docqa.config import REFUSAL, Settings
from docqa.generate import (
    ClaudeGenerator,
    Draft,
    ExtractiveGenerator,
    GenerationError,
    cost_usd,
    is_whole_sentence,
    missing_names,
)
from docqa.ingest import Chunk, Page
from docqa.overview import overview_excerpts, overview_files
from docqa.pipeline import DocumentQA
from docqa.querylog import log_query
from docqa.store import Hit

HITS = [
    Hit(Chunk("1", "zoo.pdf", 4, "Penguins eat fish and krill every day."), 0.8),
    Hit(Chunk("2", "zoo.pdf", 7, "Lions sleep for up to twenty hours a day."), 0.5),
]


@pytest.fixture
def qa(embedder, make_pdf):
    qa = DocumentQA(embedder, Settings())
    qa.add_pdf(
        make_pdf(
            "Lions sleep for up to twenty hours a day.",
            "Penguins in our zoo eat fish and krill twice a day.",
        ),
        "zoo.pdf",
    )
    return qa


class Fake:
    model = "fake"

    def __init__(self, draft):
        self.draft, self.calls = draft, 0

    def generate(self, question, hits):
        self.calls += 1
        return self.draft


def test_answer_cites_the_right_file_and_page(qa, embedder):
    answer = qa.ask("What do the penguins eat?", ExtractiveGenerator(embedder))
    assert not answer.refused
    assert "krill" in answer.text
    assert (answer.citations[0].file, answer.citations[0].page) == ("zoo.pdf", 2)


def test_weak_evidence_is_refused_before_the_model_runs(qa):
    model = Fake(None)
    answer = qa.ask("How do I reset my router password?", model)
    assert (answer.refused, answer.reason, answer.text) == (True, "weak_retrieval", REFUSAL)
    assert model.calls == 0


@pytest.mark.parametrize(
    ("text", "reason"), [(REFUSAL, "model_refused"), ("Penguins eat pizza.", "no_citation")]
)
def test_answers_without_evidence_are_withheld(qa, text, reason):
    answer = qa.ask("What do the penguins eat?", Fake(Draft(text, [], "fake")))
    assert (answer.refused, answer.reason, answer.text) == (True, reason, REFUSAL)


def test_new_version_of_a_file_replaces_the_old_one(qa, make_pdf):
    qa.add_pdf(make_pdf("The zoo is closed."), "zoo.pdf")
    assert len(qa.store) == 1


PAPER = [
    "A Study of Penguins. J. Doe. Abstract We study what penguins eat in winter. "
    "We find that krill is half of their diet. 1 Introduction Penguins are birds that swim well.",
    "2 Method We counted fish for ninety days near the coast.",
    "3 Conclusion Penguins depend on krill during the winter months. References Doe 2020.",
]


@pytest.mark.parametrize(
    "question",
    [
        "explain paper",
        "What is this paper about?",
        "Summarize penguins.pdf",
        "What's the main idea",
    ],
)
def test_broad_request_gets_a_cited_overview(embedder, make_pdf, question):
    qa = DocumentQA(embedder, Settings())
    qa.add_pdf(make_pdf(*PAPER), "penguins.pdf")
    answer = qa.ask(question, ExtractiveGenerator(embedder))
    assert (answer.refused, answer.reason) == (False, "overview")
    assert {(c.file, c.page) for c in answer.citations} == {
        ("penguins.pdf", 1),
        ("penguins.pdf", 3),
    }
    assert "krill is half" in answer.text
    assert "swim well" not in answer.text and "Doe 2020" not in answer.text


def test_overview_can_name_a_file_and_needs_no_headings(qa, embedder, make_pdf):
    qa.add_pdf(make_pdf("The rent is 900 euros and is due every month."), "lease.pdf")
    answer = qa.ask("Explain the lease document", ExtractiveGenerator(embedder))
    assert {c.file for c in answer.citations} == {"lease.pdf"}
    qa.remove_pdf("lease.pdf")
    answer = qa.ask("Explain the lease document", ExtractiveGenerator(embedder))
    assert answer.refused


BROAD = """
explain each paper
explain every paper one by one
explain all papers
Explain papers
explain the papper
sumarize the documents
Can you please summarise both documents briefly?
give me a summary of each file
what are these papers about?
What's this about
tell me about this paper in simple words
help me understand this pdf
main points of the paper
key findings?
What are the main contributions of this article?
summary
give me short explanation of the uploaded pdf
what is the purpose of this study
i want to understand this document
explain in simple english
"""


@pytest.mark.parametrize("question", BROAD.strip().splitlines())
def test_everyday_wordings_are_broad_requests(question):
    assert overview_files(question, {"zoo.pdf": "", "tax.pdf": ""}) == ["zoo.pdf", "tax.pdf"]


SPECIFIC = """
Explain quantum gravity
Tell me about tax law
paper
What is this?
explain the attention mechanism
summarize the penalty clause
What is the main idea of relativity?
How do I reset my router password?
who wrote this paper
"""


@pytest.mark.parametrize("question", SPECIFIC.strip().splitlines())
def test_other_questions_are_not_taken_for_overviews(question):
    assert overview_files(question, {"zoo.pdf": ""}) == []


def test_evaluation_questions_are_not_taken_for_overviews():
    data = json.loads((Path(__file__).parents[1] / "evals" / "questions.json").read_text("utf-8"))
    names = ["rag.pdf", "lost-in-the-middle.pdf", "hyde.pdf", "ragas.pdf", "crag.pdf"]
    files = dict.fromkeys(names, "Retrieval-Augmented Generation for Language Models")
    questions = [q["question"] for split in data.values() for kind in split.values() for q in kind]
    assert len(questions) == 46
    assert [q for q in questions if overview_files(q, files)] == []


def test_a_document_word_can_pick_the_file():
    files = {"contract.pdf": "", "paper-one.pdf": ""}
    assert overview_files("Explain the contract", files) == ["contract.pdf"]
    assert overview_files("Explain each document", files) == list(files)


@pytest.mark.parametrize(
    ("text", "whole"),
    [
        ("We propose a new method for this.", True),
        ("tuning the weights is left for later.", False),
        ("The method works well on the", False),
        ("Is there a better way? 4) Finally, we look at rank.", False),
    ],
)
def test_overviews_quote_whole_sentences_only(text, whole):
    assert is_whole_sentence(text) is whole


def test_overview_leaves_out_page_notes():
    pages = [
        Page("a.pdf", 1, "Abstract We propose a tiny model for cats. ∗Equal contribution. Fin."),
        Page("a.pdf", 2, "6 CONCLUSION AND FUTURE WORK We showed that tiny models work on"),
        Page("a.pdf", 3, "Published as a conference paper at ICLR 2022 all cats. Dogs are next."),
    ]
    texts = [hit.chunk.text for hit in overview_excerpts(pages)]
    assert "Equal contribution" not in texts[0]
    assert texts[1].startswith("We showed")
    assert texts[2].startswith("all cats")


def test_a_paper_can_be_named_by_its_title():
    files = {"1706.pdf": "Attention Is All You Need", "1810.pdf": "BERT: Pre-training"}
    assert overview_files("explain the bert paper", files) == ["1810.pdf"]
    assert overview_files("Summarize the attention paper", files) == ["1706.pdf"]
    assert overview_files("explain attention", files) == []
    assert overview_files("explain the gpt paper", files) == []


def test_overview_of_several_files_is_grouped_by_file(qa, embedder, make_pdf):
    qa.add_pdf(make_pdf(*PAPER), "penguins.pdf")
    text = qa.ask("explain each paper", ExtractiveGenerator(embedder)).text
    assert text.index("**zoo.pdf**") < text.index("Lions") < text.index("**penguins.pdf**")
    assert text.index("**penguins.pdf**") < text.index("krill is half")


def test_missing_names():
    assert missing_names("How large is Gemini?", HITS) == ["Gemini"]
    assert missing_names("What do Penguins eat?", HITS) == []


def test_log_has_latency_and_cost_but_no_question(qa, embedder, tmp_path):
    path = tmp_path / "logs" / "q.jsonl"
    log_query(qa.ask("What do the penguins eat?", ExtractiveGenerator(embedder)), path)
    line = path.read_text()
    assert json.loads(line)["cost_usd"] == 0.0
    assert json.loads(line)["retrieval_ms"] > 0
    assert "penguins" not in line.lower()


# The optional Claude mode, checked against a simulated API.


def claude(handler):
    client = anthropic.Anthropic(
        api_key="test",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return ClaudeGenerator("claude-opus-5-6", client)


def reply(content, stop_reason="end_turn"):
    return httpx2.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-6",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 1000, "output_tokens": 100},
        },
    )


def test_claude_citations_map_back_to_file_and_page():
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        citation = {
            "type": "char_location",
            "cited_text": "Lions sleep for up to twenty hours a day.",
            "document_index": 1,
            "document_title": "zoo.pdf, page 7",
            "start_char_index": 0,
            "end_char_index": 41,
        }
        return reply([{"type": "text", "text": "Up to 20 hours.", "citations": [citation]}])

    draft = claude(handler).generate("How long do lions sleep?", HITS)
    assert draft.text == "Up to 20 hours. [1]"
    assert (draft.citations[0].file, draft.citations[0].page) == ("zoo.pdf", 7)
    assert draft.cost_usd == pytest.approx(0.006)
    documents = sent["messages"][0]["content"][:-1]
    assert [d["source"]["data"] for d in documents] == [h.chunk.text for h in HITS]
    assert all(d["citations"]["enabled"] for d in documents)


def test_claude_errors_become_readable_messages():
    def rejected(request):
        error = {"type": "authentication_error", "message": "invalid x-api-key"}
        return httpx2.Response(401, json={"type": "error", "error": error})

    with pytest.raises(GenerationError, match="key was rejected"):
        claude(rejected).generate("q", HITS)
    with pytest.raises(GenerationError, match="declined"):
        claude(lambda request: reply([], "refusal")).generate("q", HITS)


def test_unknown_model_has_no_invented_price():
    assert cost_usd("some-new-model", 10, 10) is None
