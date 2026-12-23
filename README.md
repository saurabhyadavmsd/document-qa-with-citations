# Document Q&A with Citations

[![CI](https://github.com/saurabhyadavmsd/document-qa-with-citations/actions/workflows/ci.yml/badge.svg)](https://github.com/saurabhyadavmsd/document-qa-with-citations/actions/workflows/ci.yml)

[![Run live](docs/run-live.svg)](https://saurabhyadavmsd-document-qa-with-citations-app-rhc6dq.streamlit.app)

The button opens the app in your browser. There is nothing to install, and sample papers are included.
If the app is asleep, press the wake-up button and wait about a minute.

Upload PDFs and ask questions about them. Every answer comes from the documents and names its
file and page. When the evidence is weak, the app says "I don't know".

It runs for free: no API key, no paid service, and your documents stay in memory.

[![An answer with its sources](docs/answer.png)](https://saurabhyadavmsd-document-qa-with-citations-app-rhc6dq.streamlit.app)

## Results

Measured on 20 questions about five research papers (70 pages), plus 10 questions that the
papers cannot answer. All numbers are from the free mode, on a 4-core CPU without a GPU.

| Chunk size | Search | Hit rate@1 | Hit rate@3 | Hit rate@5 | MRR@10 | Correct answers |
|---|---|---|---|---|---|---|
| 300 tokens | vector | 20% | 45% | 45% | 0.33 | 50% |
| 300 tokens | vector + keyword | 50% | 55% | 60% | 0.56 | 55% |
| 500 tokens | vector | 25% | 50% | 65% | 0.44 | 55% |
| **500 tokens** | **vector + keyword** | 30% | 80% | **100%** | 0.57 | **65%** |
| 800 tokens | vector | 30% | 70% | 80% | 0.51 | 60% |
| 800 tokens | vector + keyword | **50%** | **85%** | 90% | **0.67** | 60% |

**Choice: 500 tokens with vector + keyword search.** The app passes the top 5 chunks on, so hit
rate@5 matters most. 800-token chunks rank the right chunk first more often, but they miss
more questions within the top 5 and make each prompt 60% longer.

| Metric (chosen setup) | Result | How it is measured |
|---|---|---|
| Faithfulness | 100% | Share of quotes found word for word on the cited page. The free mode only quotes, so this checks the citations, not the reasoning. |
| Answer relevance | 0.67 | Mean cosine similarity between question and answer. A proxy, not a human score. |
| Refuses off-topic questions | 5 of 5 | Such as "How do I reset my router password?" |
| Refuses near-topic questions | 3 of 5 | About AI, but not answered in the papers |
| Refuses answerable questions | 0 of 20 | Lower is better |
| Latency per query | 0.28 s median, 0.58 s max | Search and answer together |
| Cost per query | $0 | Everything runs locally |

Raw results, with every answer: [`evals/results/retrieval.json`](evals/results/retrieval.json).

## How it works

```mermaid
flowchart LR
    A[PDF] -->|PyMuPDF| B[Text per page]
    B -->|LangChain splitter| C[Chunks with file + page]
    C -->|MiniLM embeddings| D[(Chroma)]
    C --> E[(BM25 keywords)]
    Q[Question] --> D & E
    D & E -->|rank fusion| F[Top 5 chunks]
    F --> G{Evidence strong enough?}
    G -->|no| H[I don't know]
    G -->|yes| I[Answer + file + page]
```

| Step | Code | Notes |
|---|---|---|
| 1. Extract | [`ingest.py`](src/docqa/ingest.py) | Text per page. Repairs ligatures, split words and footnote numbers. |
| 2. Chunk | [`ingest.py`](src/docqa/ingest.py) | 500 tokens, 15% overlap. A chunk never crosses a page, so page citations are exact. |
| 3. Embed and store | [`embeddings.py`](src/docqa/embeddings.py), [`store.py`](src/docqa/store.py) | `all-MiniLM-L6-v2` on the CPU, stored in Chroma. |
| 4. Retrieve | [`store.py`](src/docqa/store.py) | Vector and BM25 results are merged with reciprocal rank fusion. |
| 5. Answer and cite | [`generate.py`](src/docqa/generate.py) | Quotes the best matching sentences with file and page. |
| 6. Refuse | [`pipeline.py`](src/docqa/pipeline.py) | See below. |
| 7. Log | [`querylog.py`](src/docqa/querylog.py) | Latency and cost per query, without the question text. |

**When the app says "I don't know"**

- The best similarity score is below 0.33. This limit was set on 8 separate calibration
  questions, not on the test questions.
- The question names something that the retrieved chunks never mention, such as "Gemini".
- An answer has no citation.

**Broad requests**

No passage resembles the words "explain this paper", so similarity search cannot serve such a
request. [`overview.py`](src/docqa/overview.py) recognises it and quotes key sentences from the
abstract and the conclusion of each document instead, or from the first pages when it has neither. These
quotes have file and page citations too. A request can name a document by words from its title,
as in "explain the BERT paper". The results above do not cover this feature.

**Two problems found on the way**

- MiniLM reads only 256 tokens and silently ignores the rest, so half of every 500-token chunk
  was at risk of never being indexed. Long chunks are now embedded in windows and averaged.
- Vector search alone left the right chunk out of the top 5 for 7 of 20 questions, for example
  the one about 100-word Wikipedia chunks. Adding keyword search raised hit rate@5 from 65% to
  100%.

![The app refuses a question that the documents cannot answer](docs/refusal.png)

## Run it

Needs Python 3.12 or newer.

```bash
git clone https://github.com/saurabhyadavmsd/document-qa-with-citations
cd document-qa-with-citations
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The first start downloads the embedding model (80 MB). Click **Load 5 sample research papers**
to try the app without your own files.

Tests and evaluation:

```bash
pip install -r requirements-dev.txt
pytest
python evals/run_retrieval.py   # rebuilds the tables above, about 2 minutes
```

### Deploy for free

[Open the pre-filled deploy page](https://share.streamlit.io/deploy?repository=saurabhyadavmsd/document-qa-with-citations&branch=main&mainModule=app.py)
on Streamlit Community Cloud, select Python 3.12 or newer under **Advanced settings**, and click
**Deploy**. No secrets are needed.

### Optional: answers written by Claude

The free mode quotes sentences. With an `ANTHROPIC_API_KEY` in the environment or in the
Streamlit secrets, the sidebar offers a switch that lets Claude write the answer from the same
chunks, using the API's citations feature. This mode costs money, and it is tested only against
a simulated API. None of the results above come from it.

## Limits

- 20 questions are a small test: one question is 5 percentage points. Keyword search was added
  after a first look at the test results, so the scores may be somewhat optimistic.
- In 7 of 20 cases the right chunk was found, but the quoted sentences did not contain the full
  expected answer. The retrieved chunks are always shown, so the user can check.
- Near-topic questions can still get an unhelpful quote instead of "I don't know" (2 of 5).
- Broad requests are recognised by fixed lists of English words, with small typos allowed.
- "Correct" means that the expected key phrases are in the answer.
- Scanned PDFs need OCR first. Every question stands alone, without chat history.

## License

[MIT](LICENSE). PyMuPDF, a dependency, is licensed under AGPL-3.0. The sample papers are
downloaded from arXiv's public bucket and are not part of this repository.
