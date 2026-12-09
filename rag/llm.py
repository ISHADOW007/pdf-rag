"""Thin wrappers around Gemini, so the rest of the code does not depend on the SDK."""
from functools import lru_cache

from google import genai
from google.genai import types
from langchain_google_genai import ChatGoogleGenerativeAI

from rag import config

EMBED_BATCH = 50


@lru_cache
def _client() -> genai.Client:
    return genai.Client()  # reads GEMINI_API_KEY from the environment


def _embed(texts: list[str]) -> list[list[float]]:
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start:start + EMBED_BATCH]
        # One Content object per text, so we get one vector per text.
        result = _client().models.embed_content(
            model=config.EMBED_MODEL,
            contents=[types.Content(parts=[types.Part(text=t)]) for t in batch],
        )
        if len(result.embeddings) != len(batch):
            raise RuntimeError(
                f"Expected {len(batch)} vectors, got {len(result.embeddings)}"
            )
        vectors.extend(list(e.values) for e in result.embeddings)
    return vectors


# gemini-embedding-2 is told the task through a text prefix.
def embed_documents(texts: list[str]) -> list[list[float]]:
    return _embed([f"title: none | text: {t}" for t in texts])


def embed_query(query: str) -> list[float]:
    return _embed([f"task: search result | query: {query}"])[0]


class GeminiLLM:
    def __init__(self):
        self.model = ChatGoogleGenerativeAI(model=config.LLM_MODEL, max_retries=3)

    def text(self, prompt: str) -> str:
        return str(self.model.invoke(prompt).text).strip()

    def structured(self, schema, prompt: str):
        """Return an instance of the Pydantic `schema`."""
        return self.model.with_structured_output(schema).invoke(prompt)
