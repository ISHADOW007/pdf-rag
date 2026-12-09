"""One entry point used by the UI, the API and the evaluation."""
from rag.graph import build_graph
from rag.llm import GeminiLLM
from rag.retrieve import Retriever


def load(doc_id: str):
    """Build the question-answering graph for an indexed document."""
    return build_graph(Retriever(doc_id).search, GeminiLLM())
