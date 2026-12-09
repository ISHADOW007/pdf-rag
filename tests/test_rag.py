"""Offline tests: no API key and no network needed."""
from rag import config
from rag.graph import REFUSAL, Grade, Grounding, build_graph, cited_pages
from rag.ingest import chunk_pages
from rag.retrieve import rrf

CHUNK = {"id": "p2-0", "page": 2, "text": "Leave is 20 days."}


class FakeLLM:
    def __init__(self, relevant=(1,), supported=True, answer="20 days [p. 2]"):
        self.relevant, self.supported, self.answer = list(relevant), supported, answer

    def structured(self, schema, prompt):
        if schema is Grade:
            return Grade(relevant=self.relevant)
        return Grounding(supported=self.supported)

    def text(self, prompt):
        return "new query" if prompt.startswith("A search") else self.answer


def run(llm, chunks=(CHUNK,)):
    graph = build_graph(lambda query: list(chunks), llm)
    return graph.invoke({"question": "How much leave?"})


def test_chunks_overlap_and_keep_page_numbers():
    words = " ".join(str(n) for n in range(25))
    chunks = chunk_pages([words, "", "short page"], size=10, overlap=2)
    assert [c["page"] for c in chunks] == [1, 1, 1, 3]
    assert chunks[0]["text"].split()[-2:] == chunks[1]["text"].split()[:2]
    assert chunks[2]["text"].split()[-1] == "24"
    assert len({c["id"] for c in chunks}) == len(chunks)


def test_rrf_prefers_items_found_by_both():
    assert rrf([["a", "b"], ["b", "c"]])[0] == "b"


def test_citations_outside_context_are_dropped():
    assert cited_pages("x [p. 2] y [pp. 2, 9]", [CHUNK]) == [2]


def test_good_retrieval_answers_with_citation():
    result = run(FakeLLM())
    assert result["answer"] == "20 days [p. 2]"
    assert result["pages"] == [2]


def test_weak_retrieval_rewrites_then_refuses():
    result = run(FakeLLM(relevant=[]))
    assert result["rewrites"] == config.MAX_REWRITES
    assert result["answer"] == REFUSAL


def test_unsupported_answer_is_rejected():
    result = run(FakeLLM(supported=False))
    assert result["answer"] == REFUSAL
    assert result["pages"] == []


def test_empty_search_refuses():
    assert run(FakeLLM(), chunks=())["answer"] == REFUSAL


def test_missing_answer_retries_before_refusing():
    result = run(FakeLLM(answer=REFUSAL))
    assert result["rewrites"] == config.MAX_REWRITES
    assert result["answer"] == REFUSAL
