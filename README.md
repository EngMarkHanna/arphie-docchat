# DocChat

DocChat is a small local Streamlit app for asking questions over a mixed folder
of personal documents. It supports `.md`, `.txt`, and text-based `.pdf` files,
answers with inline citations, and exposes the retrieval trace so the user can
see what evidence was actually sent to the model.

See [PROCESS.md](PROCESS.md) for the AI-tools writeup.

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

copy .env.example .env
# macOS/Linux: cp .env.example .env
# add OPENAI_API_KEY to .env

streamlit run app.py
```

Notes:

- First run downloads the local reranker model
  `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- The app is local and session-based. Rebuild the index after a restart.
- Streamlit uploads multiple files rather than a true OS folder picker; select
  the files from the folder you want to ask about.

## What I Built

- A Streamlit chat UI for uploading `.md`, `.txt`, and `.pdf` documents.
- A loader/chunker/embedding pipeline using OpenAI embeddings and in-memory
  FAISS.
- A LangGraph `StateGraph` that runs:

```text
contextualize -> retrieve + rerank -> maybe rewrite -> answer
```

- A retrieval trace under every answer. Green chunks were sent to the answer
  model; red chunks were retrieved but dropped from final context.
- Inline citations like `[risk.pdf p.3 #c34]`, where `#c34` is the chunk id.
- An eval harness in `eval.py` that checks in-corpus answers, cross-document
  questions, follow-up questions, and refusals.

## Why This Shape

I used Streamlit because it gets a useful reviewer-facing UI on screen quickly.
I used LangGraph because the app has one deterministic branch: if the first
retrieval score is weak, rewrite the query three ways, retrieve again, merge the
best chunks, then answer. A plain chat chain would hide that control flow.

Retrieval is hybrid in spirit but simple in implementation:

- FAISS finds candidate chunks with embeddings.
- A local cross-encoder reranker scores `(query, chunk)` pairs.
- If the top rerank score is below `0.35`, the graph asks the LLM for three
  alternate search queries and merges the best reranked chunks.
- A per-source cap keeps multi-document questions from being dominated by one
  file when several sources are relevant.

The answer model is instructed to use only retrieved passages, cite claims, and
refuse when the indexed documents do not contain the answer.

## How To Tell If It Worked

Run the UI:

```powershell
streamlit run app.py
```

Run the eval harness:

```powershell
python eval.py
```

`eval.py` indexes `test_folder/` and runs two phases:

- Phase A (15 cases, each in a separate session): three single-document
  questions per doc against Risk, Monopoly, and Romeo and Juliet; three
  cross-document questions that require chunks from 2+ files; and three
  out-of-corpus refusal cases.
- Phase B (6 cases, one shared session): two questions per doc, mixed
  together, with some turns intentionally context-dependent ("that first
  board game", "the play we discussed") to exercise the contextualize node.

The judge is an LLM (`gpt-5.4-mini`), so this is a smoke eval rather than a
scientific benchmark. It is still useful because it catches obvious retrieval
misses, refusal failures, and broken multi-turn behavior.

## When To Trust The Output

Trust the answer more when:

- The cited chunks are green in the trace.
- The top rerank scores are clearly positive.
- The answer quotes or closely paraphrases the cited passages.

Trust it less when:

- Scores are near or below zero.
- Only one weak chunk supports a broad answer.
- The question asks for information that may not exist in the uploaded docs.

Refusal is intentional. If the app says it could not find the answer in the
indexed documents, that is usually better than inventing a confident answer.

## Edge Cases Handled

- Unsupported file types are skipped with a reason.
- Corrupt or unreadable PDFs are skipped.
- Scanned PDFs with no extractable text are skipped.
- Empty text files are skipped.
- Non-UTF-8 text is decoded with replacement characters.
- Missing `OPENAI_API_KEY` is surfaced in the sidebar.
- Additional files can be added to an existing index without re-embedding the
  files already indexed.
- Duplicate uploads are skipped when adding to an existing index.
- Multi-turn follow-ups are rewritten into standalone search queries before
  retrieval.
- Answers containing dollar amounts render correctly in Streamlit instead of
  being interpreted as LaTeX.
- Malformed rewrite JSON falls back safely.

## Skipped On Purpose

- OCR for scanned PDFs.
- Tables, images, and layout-aware PDF parsing.
- Persistent indexes across app restarts.
- True folder watching or drag-and-drop directory ingestion.
- Multi-user auth or permissions.
- Calibrated thresholds. `0.35` is a hand-picked rerank score threshold.
- Full automated citation verification.

## Next 4 Hours

1. Build a better eval set with expected source chunks, citation precision, and
   refusal precision instead of only LLM-judged answer correctness.
2. Try different rerankers and compare latency/quality against
   `ms-marco-MiniLM-L-6-v2`.
3. Compare FAISS with Chroma, LanceDB, or a simple SQLite-backed store for
   persistence and easier inspection.
4. Add question decomposition for harder compound prompts: split multi-part
   questions by topic/source, retrieve separately, then synthesize.
5. Add BM25 keyword candidates before reranking for names, dates, acronyms, and
   exact phrases.
6. Make chunking more document-aware, especially Markdown headings and PDF page
   boundaries.

## Weakest Part

The weakest part is measurement. The retrieval threshold, rewrite strategy, and
per-source cap are plausible, but they are not tuned against a labeled query
set. The current eval is good enough to catch regressions, not good enough to
prove retrieval quality.

The second weakest part is document parsing. Text extraction is intentionally
basic; scanned PDFs, tables, and image-heavy documents are out of scope.

## Known Limitation

Compound cross-document questions are only partially reliable. Two-document
questions usually work when both topics are well represented in retrieval, but
questions with a rare dominant token can pull search toward one file and miss
the other. Three-document questions are weaker because the per-source cap helps
balance coverage but can thin each topic too much.

I tried a per-source cap, which helped when all topics were already in the
candidate pool. I rejected always-on multi-query rewrite because it shifted
which cases failed and made some single-topic answers worse. The principled fix
is question decomposition: split compound questions into sub-questions, retrieve
for each one separately, then synthesize.

## Project Layout

```text
app.py              Streamlit UI
eval.py             LLM-judged smoke eval
rag/
  ingest.py         loaders, chunking, OpenAI embeddings, FAISS index
  retriever.py      FAISS search, cross-encoder rerank, retrieval trace
  agent.py          LangGraph graph, rewrites, answering, memory
sample_docs/        tiny Markdown/text sample docs
test_folder/        eval corpus used by eval.py
requirements.txt
.env.example
.gitignore
PROCESS.md
```

## Config Knobs

- [rag/ingest.py](rag/ingest.py): `CHUNK_SIZE`, `CHUNK_OVERLAP`, `EMBED_MODEL`
- [rag/retriever.py](rag/retriever.py): `FETCH_K`, `RETURN_K`, `RERANK_MODEL`
- [rag/agent.py](rag/agent.py): `CHAT_MODEL`, `WEAK_SCORE`, `FINAL_K`,
  `NUM_REWRITES`, `HISTORY_TURNS`
