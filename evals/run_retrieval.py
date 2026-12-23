"""Compare three chunk sizes, with and without keyword search. Free: no API key needed.

python evals/run_retrieval.py
"""

import statistics as st
from dataclasses import replace

from common import build, download_samples, has_evidence, is_correct, load_questions, save, squash

from docqa.config import Settings
from docqa.generate import ExtractiveGenerator
from docqa.ingest import extract_pages

CHUNK_SIZES = (300, 500, 800)
CONTEXT_BUDGET = 2500  # tokens; compares chunk sizes at the same prompt length
MARGIN = 0.05


def retrieval_metrics(qa, items: list[dict], hybrid: bool, size: int) -> dict:
    ranks = []
    for item in items:
        hits = qa.store.search(item["question"], 10, hybrid)
        ranks.append(next((i for i, h in enumerate(hits, 1) if has_evidence(h.chunk, item)), None))

    def hit_rate(k: int) -> float:
        return sum(r is not None and r <= k for r in ranks) / len(ranks)

    return {
        "hit_rate@1": hit_rate(1),
        "hit_rate@3": hit_rate(3),
        "hit_rate@5": hit_rate(5),
        "mrr@10": round(sum(1 / r for r in ranks if r) / len(ranks), 3),
        f"hit_rate@{CONTEXT_BUDGET}_tokens": hit_rate(CONTEXT_BUDGET // size),
        "ranks": {item["id"]: r for item, r in zip(items, ranks, strict=True)},
    }


def calibrate(qa, items: list[dict]) -> float:
    """Lowest top score of an answerable calibration question, minus a safety margin."""
    k, hybrid = qa.settings.top_k, qa.settings.hybrid
    lowest = min(max(h.score for h in qa.store.search(q["question"], k, hybrid)) for q in items)
    return round(lowest - MARGIN, 2)


def faithfulness(answers: list, pages: dict) -> float:
    """Share of quotes that stand word for word on the page they cite."""
    quotes = [c for _, a in answers for c in a.citations]
    return st.mean(squash(c.quote) in pages[c.file, c.page] for c in quotes)


def answer_relevance(embedder, answers: list) -> float:
    """Mean cosine similarity between a question and its answer. A proxy, not a human score."""
    scores = []
    for item, answer in answers:
        if not answer.refused:
            quotes = " ".join(c.quote for c in answer.citations)
            question_vector, answer_vector = embedder.embed([item["question"], quotes])
            scores.append(float(question_vector @ answer_vector))
    return round(st.mean(scores), 3)


def answer_metrics(qa, test: dict, pages: dict) -> dict:
    generator = ExtractiveGenerator(qa.embedder)
    qa.ask("warm up", generator)
    answers = [(q, qa.ask(q["question"], generator)) for q in test["answerable"]]
    refusals = {q["id"]: qa.ask(q["question"], generator).refused for q in test["unanswerable"]}
    kinds = {q["id"]: q["kind"] for q in test["unanswerable"]}
    latency = sorted(a.retrieval_ms + a.generation_ms for _, a in answers)
    return {
        "correct_answers": sum(is_correct(a.text, q) for q, a in answers) / len(answers),
        "faithfulness": faithfulness(answers, pages),
        "answer_relevance": answer_relevance(qa.embedder, answers),
        "wrongly_refused": sum(a.refused for _, a in answers) / len(answers),
        **{
            f"refused_{kind}": st.mean(r for id_, r in refusals.items() if kinds[id_] == kind)
            for kind in ("off_topic", "near_topic")
        },
        "retrieval_ms_median": round(st.median(a.retrieval_ms for _, a in answers), 1),
        "total_ms_median": round(st.median(latency), 1),
        "total_ms_max": round(latency[-1], 1),
        "cost_usd_per_query": 0.0,
        "per_question": [
            {"id": q["id"], "correct": is_correct(a.text, q), "answer": a.text} for q, a in answers
        ],
    }


def main() -> None:
    data = load_questions()
    test = data["test"]
    pages = {
        (page.file, page.page): squash(page.text)
        for path in download_samples()
        for page in extract_pages(path.read_bytes(), path.name)
    }
    results = []
    for size in CHUNK_SIZES:
        qa = build(Settings(chunk_tokens=size))
        for hybrid in (False, True):
            qa.settings = replace(qa.settings, hybrid=hybrid, min_score=-1)
            threshold = calibrate(qa, data["calibration"]["answerable"])
            qa.settings = replace(qa.settings, min_score=threshold)
            results.append(
                {
                    "chunk_tokens": size,
                    "search": "hybrid" if hybrid else "vector",
                    "chunks": len(qa.store),
                    "threshold": threshold,
                    "retrieval": retrieval_metrics(qa, test["answerable"], hybrid, size),
                    "extractive": answer_metrics(qa, test, pages),
                    "calibration": answer_metrics(qa, data["calibration"], pages),
                }
            )
    save("retrieval.json", {"questions": len(test["answerable"]), "runs": results})

    print("chunk search  hit@1 hit@3 hit@5  MRR   hit@budget thresh | correct off-topic near ms")
    for r in results:
        m, e = r["retrieval"], r["extractive"]
        print(
            f"{r['chunk_tokens']:5} {r['search']:7} {m['hit_rate@1']:.2f}  {m['hit_rate@3']:.2f}"
            f"  {m['hit_rate@5']:.2f}  {m['mrr@10']:.3f}"
            f"  {m[f'hit_rate@{CONTEXT_BUDGET}_tokens']:.2f}       {r['threshold']:.2f}  |"
            f" {e['correct_answers']:.2f}    {e['refused_off_topic']:.2f}"
            f"      {e['refused_near_topic']:.2f} {e['total_ms_median']:.0f}"
            f"  wrongly refused {e['wrongly_refused']:.2f}"
            f"  faithful {e['faithfulness']:.2f}  relevance {e['answer_relevance']:.2f}"
        )


if __name__ == "__main__":
    main()
