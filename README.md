# Ask your PDF: Advanced RAG with LangGraph

Upload a PDF, ask a question, and get an answer with page citations. If the document does
not contain the answer, the app says so instead of guessing.

**Stack:** Python 3.12 · LangGraph · Gemini · Chroma · BM25 · cross-encoder reranker ·
Streamlit · FastAPI

![Answer with a page citation](docs/screenshots/2-answer.png)

## Contents
- [Features](#features)
- [Architecture](#architecture)
- [Setup](#setup)
- [Usage](#usage)
- [Screenshots](#screenshots)
- [Configuration](#configuration)
- [Evaluation and findings](#evaluation-and-findings)
- [Project structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Limitations and future work](#limitations-and-future-work)

## Features

| Basic RAG | This project |
|---|---|
| Vector search only | Vector + keyword (BM25) search, merged with Reciprocal Rank Fusion |
| Uses whatever is retrieved | Reranks, then grades which passages actually help |
| One attempt | Rewrites the query and retries, at most twice |
| Always answers | Checks the answer is supported, otherwise refuses |
| No sources | Cites PDF page numbers, validated in code |
| "Looks fine" | Measured with a 30-question evaluation |

## Architecture

![Architecture diagram](docs/architecture.svg)

### Detailed pipeline, step by step
Every stage from PDF upload to cited answer, with values from a real run.
([SVG version](docs/rag-pipeline.svg))

![Detailed RAG pipeline: indexing, chunking, search, reranking and answer checks](docs/rag-pipeline.png)

### 1. Indexing
Text is extracted page by page and split into chunks of 180 words with a 40-word overlap.
A chunk never crosses a page, so each citation points to one page. Vectors are stored in
Chroma under an id built from the file contents and settings, so the same PDF is not
embedded twice.

### 2. Retrieval
- **Vector search** matches meaning.
- **BM25** matches exact words and gives rare words more weight.
- **RRF** merges both lists using ranks only, so their different score scales do not matter.
- A **cross-encoder** reads the question and each candidate together and keeps the best 5.
  It runs locally.

### 3. Answer loop (LangGraph)

| Node | Job | Next |
|---|---|---|
| `retrieve` | search with the current query | `grade` |
| `grade` | keep only passages that help | `generate`, `rewrite` or `refuse` |
| `generate` | answer from the passages with citations | `check`, `rewrite` or `refuse` |
| `check` | is every claim supported? | end, or reject the answer |
| `rewrite` | write a better search query | `retrieve` |
| `refuse` | say it was not found | end |

## Setup

**You need**
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (it installs Python 3.12 if needed)
- A [Gemini API key](https://aistudio.google.com/apikey)

**Steps** (run inside the project folder)

```bash
uv sync                      # install dependencies
cp -n .env.example .env      # create your settings file (keeps an existing one)
```

Add your key to `.env`:

```ini
AI_PROVIDER=gemini
AI_MODEL=gemini-3.6-flash
GEMINI_API_KEY=your-key-here
```

Check that the key and models work:

```bash
uv run python check_key.py
```

`.env` is listed in `.gitignore`. Never commit it.

## Usage

### Web app
```bash
uv run streamlit run app.py
```
Open http://localhost:8501, upload a PDF and type a question. The first question downloads
the reranker model, so it takes longer.

### REST API
```bash
uv run uvicorn api:app
```
Interactive docs are at http://127.0.0.1:8000/docs.

```bash
curl -F file=@data/nist_ai_rmf.pdf http://127.0.0.1:8000/upload
# {"doc_id":"doc-806289e02f0de206"}

curl http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
  -d '{"doc_id":"doc-806289e02f0de206","question":"What does GOVERN 1.6 require?"}'
```

The response holds `answer`, `pages` (cited pages) and `steps` (what the graph did).

### Tests and evaluation
```bash
uv run pytest                                     # 8 offline tests, no API calls
uv run python eval/run_eval.py                    # full evaluation (calls Gemini)
uv run python eval/run_eval.py --retrieval-only   # retrieval scores only
```

## Screenshots

### Upload
![Upload screen](docs/screenshots/1-upload.png)

### Sources behind an answer
![Source passage with page number](docs/screenshots/3-sources.png)

### Steps the graph took
![Retrieve, grade, generate, check](docs/screenshots/4-steps.png)

### A question the document cannot answer
The app rewrites the query twice, finds nothing relevant and refuses.

![Rewrites followed by a refusal](docs/screenshots/5-refusal.png)

### API docs
![FastAPI documentation page](docs/screenshots/6-api.png)

## Configuration

| Setting | Where | Default |
|---|---|---|
| `AI_MODEL` | `.env` | `gemini-3.6-flash` |
| `EMBED_MODEL` | `.env` | `gemini-embedding-2` |
| `CHUNK_WORDS` / `CHUNK_OVERLAP` | `rag/config.py` | 180 / 40 |
| `CANDIDATES` (per search method) | `rag/config.py` | 20 |
| `TOP_K` (passages given to the model) | `rag/config.py` | 5 |
| `RRF_K` | `rag/config.py` | 60 |
| `MAX_REWRITES` | `rag/config.py` | 2 |

Only Gemini is supported as `AI_PROVIDER`.

## Evaluation and findings

### Method
- **Document:** [NIST AI Risk Management Framework 1.0](https://doi.org/10.6028/NIST.AI.100-1),
  48 pages, 126 chunks (`data/nist_ai_rmf.pdf`).
- **Questions:** 25 with a known answer and page, and 5 the document cannot answer
  (`eval/golden.json`).
- **Models:** `gemini-3.6-flash`, `gemini-embedding-2`.
- **hit@k:** share of questions with a correct page in the top k results.
- **MRR:** average of 1/rank of the first correct result.
- **Correct / faithful:** judged by the LLM against a reference answer and the passages.

### Retrieval

| Method | hit@1 | hit@5 | MRR |
|---|---|---|---|
| Vector only | 0.76 | **1.00** | 0.87 |
| BM25 only | 0.68 | 0.80 | 0.71 |
| Hybrid (RRF) | 0.68 | 0.92 | 0.78 |
| Hybrid + rerank | **0.84** | 0.96 | **0.88** |

### Answers

| Measure | Score |
|---|---|
| Correct | 24/25 |
| Faithful (of those answered) | 24/24 |
| Wrongly refused | 1/25 |
| Unanswerable questions refused | 5/5 |

### Findings
1. **Reranking gave the best first result**, raising hit@1 from 0.68 (hybrid) to 0.84.
2. **Hybrid search did not beat vector search here.** Vector search had the best hit@5, and
   hybrid + rerank leads on MRR by only 0.01.
3. **BM25 is weak on this document** because words such as "risk" appear on almost every
   page. In one traced case this pushed the defining passage down after merging.
4. **A failed case changed the design.** "How does the framework define risk?" was refused
   because the graph gave up when the answer step found nothing. It now rewrites and
   retries, with a test for that path.
5. **Results vary between runs.** Two runs each scored 24/25 but missed different
   questions. The second miss answered correctly in 3 of 3 later attempts.

### How far to trust these numbers
- One document and 25 questions: each question is worth 4 points.
- A hit means the right page was retrieved, not necessarily the right passage.
- The same model writes and judges the answers.
- The retry fix was made after seeing a failure in this question set.

## Project structure

```
.
├── app.py              # Streamlit UI
├── api.py              # FastAPI: /upload, /ask
├── check_key.py        # verifies API key and models
├── rag/
│   ├── config.py       # settings
│   ├── ingest.py       # PDF -> chunks -> Chroma
│   ├── retrieve.py     # vector, BM25, RRF, rerank
│   ├── graph.py        # LangGraph workflow
│   ├── llm.py          # Gemini calls
│   └── pipeline.py     # joins retriever and graph
├── eval/               # test questions and scoring
├── tests/              # offline tests
├── data/               # sample PDF
└── docs/               # diagram and screenshots
```

## Troubleshooting

| Problem | Fix |
|---|---|
| API key error | Check `GEMINI_API_KEY` in `.env`, then run `check_key.py` |
| Model not found | Set `AI_MODEL` to a model your key can use |
| "No text found" | The PDF is scanned images; OCR is not supported |
| First answer is slow | The reranker model is downloading |
| Stale or broken index | Delete the `storage/` folder and upload again |

## Limitations and future work
- No OCR, and tables and figures are not parsed specially.
- No chat memory, so follow-up questions need full context.
- No authentication or upload size limit on the API; run it locally only.
- Passage text from the PDF goes into prompts, so prompt injection is reduced but not
  prevented.
- Each answer needs several model calls, which adds time and cost.

Possible next steps: compare chunk sizes, evaluate on more documents, add chat memory and
OCR.
