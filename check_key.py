"""Confirm the API key works with the configured models:  uv run python check_key.py"""
from rag import config, llm

print(f"{config.EMBED_MODEL}: {len(llm.embed_documents(['one', 'two']))} vectors for 2 texts")
print(f"{config.LLM_MODEL}: {llm.GeminiLLM().text('Reply with the word OK')}")
