"""Measure retrieval and answer quality.

    uv run python eval/run_eval.py                    # everything
    uv run python eval/run_eval.py --retrieval-only   # cheaper
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pydantic import BaseModel, Field

from rag.graph import REFUSAL, build_graph, format_chunks
from rag.ingest import ingest
from rag.llm import GeminiLLM
from rag.retrieve import MODES, Retriever


class Verdict(BaseModel):
    correct: bool = Field(description="The answer agrees with the reference answer.")
    faithful: bool = Field(description="Every claim in the answer is backed by the passages.")


def first_hit_rank(chunks: list[dict], pages: list[int]) -> int | None:
    return next((n for n, c in enumerate(chunks, 1) if c["page"] in pages), None)


def eval_retrieval(retriever, rows) -> dict:
    results = {}
    print(f"\nRetrieval on {len(rows)} answerable questions")
    print(f"{'method':<16}{'hit@1':>8}{'hit@5':>8}{'MRR':>8}")
    for mode in MODES:
        ranks = [first_hit_rank(retriever.search(r["question"], mode), r["pages"]) for r in rows]
        scores = {
            "hit@1": sum(r == 1 for r in ranks) / len(ranks),
            "hit@5": sum(r is not None for r in ranks) / len(ranks),
            "mrr": sum(1 / r for r in ranks if r) / len(ranks),
        }
        results[mode] = scores
        print(f"{mode:<16}{scores['hit@1']:>8.2f}{scores['hit@5']:>8.2f}{scores['mrr']:>8.2f}")
    return results


def eval_answers(retriever, rows) -> dict:
    llm = GeminiLLM()
    graph = build_graph(retriever.search, llm)
    details = []
    for row in rows:
        state = graph.invoke({"question": row["question"]})
        item = {"question": row["question"], "answer": state["answer"],
                "answerable": bool(row["pages"]), "refused": REFUSAL in state["answer"],
                "rewrites": state.get("rewrites", 0)}
        if item["answerable"] and not item["refused"]:
            verdict = llm.structured(Verdict, (
                f"Question: {row['question']}\nReference answer: {row['answer']}\n"
                f"Answer to judge: {state['answer']}\n\n{format_chunks(state['chunks'])}"
            ))
            item.update(verdict.model_dump())
        details.append(item)
        print(".", end="", flush=True)

    answerable = [d for d in details if d["answerable"]]
    answered = [d for d in answerable if not d["refused"]]
    unanswerable = [d for d in details if not d["answerable"]]
    summary = {
        "correct": f"{sum(d.get('correct', False) for d in answerable)}/{len(answerable)}",
        "faithful": f"{sum(d['faithful'] for d in answered)}/{len(answered)}",
        "wrongly_refused": f"{len(answerable) - len(answered)}/{len(answerable)}",
        "correctly_refused": f"{sum(d['refused'] for d in unanswerable)}/{len(unanswerable)}",
    }
    print("\n\nAnswers")
    for name, value in summary.items():
        print(f"{name:<20}{value}")
    for d in details:
        failed = (not d["refused"]) if not d["answerable"] else not d.get("correct", False)
        if failed:
            print(f"\nFAILED: {d['question']}\n  got: {d['answer'][:200]}")
    return {"summary": summary, "details": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", default=ROOT / "data/nist_ai_rmf.pdf")
    parser.add_argument("--golden", default=ROOT / "eval/golden.json")
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    rows = json.loads(Path(args.golden).read_text())
    retriever = Retriever(ingest(args.pdf))
    report = {"retrieval": eval_retrieval(retriever, [r for r in rows if r["pages"]])}
    if not args.retrieval_only:
        report["answers"] = eval_answers(retriever, rows)
    (ROOT / "eval/results.json").write_text(json.dumps(report, indent=2))
