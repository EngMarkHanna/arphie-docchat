# How I Used AI Tools

I used Claude Code as my main AI collaborator while building this, and used
Codex/GPT-5.5 for a second-opinion pass near the end. I did not treat either
tool as the decision-maker. My pattern was: explain what I wanted, ask for a
draft or options, run the app, then decide what to keep or change.

## What I Used

- **Claude Code**: scaffolding, code changes, Streamlit UI, LangGraph graph,
  README drafts, and debugging help. One concrete example: it wrote the first
  cut of `cap_by_source`; I asked for a floor of 2 after thinking through what
  would happen with many sources and only one chunk per source.
- **Codex / GPT-5.5**: planning feedback, architecture sanity checks, and final
  deliverables cleanup. One concrete example: it caught that my README explained
  what the rewriter did, but not clearly enough why it existed.

I did not use Copilot or another inline autocomplete tool.

## Where Claude Helped

Claude was useful for getting the first working version together quickly. It
helped with the document loaders, Streamlit session state, FAISS setup, OpenAI
embeddings, the local reranker, and the LangGraph nodes.

It also suggested a few edge cases I wanted in the submission:

- Skip unreadable PDFs instead of crashing.
- Detect scanned PDFs with no extractable text.
- Skip empty files.
- Decode weird text files with replacement characters.
- Fall back safely if the query rewriter returns bad JSON.

Claude was also helpful for documentation. I gave it the rubric and asked it to
shape the README around what the evaluator cares about: how to run the app, why
I chose the architecture, what I skipped, how I tested, and what I think is
weakest.

## Where I Took The Lead

My initial direction was Streamlit plus a RAG backend. Claude and GPT both
suggested that a plain LangChain RAG app would be enough. I agreed it would
work, but I wanted something more inspectable and more opinionated than a single
retrieve-then-answer chain.

That is why I chose a LangGraph `StateGraph`. The important branch is simple:
if retrieval looks weak, rewrite the question and retrieve again. I wanted that
control flow to be explicit rather than hidden inside a ReAct loop.

I also pushed for the retrieval trace. Citations are useful, but they do not
show the reviewer which chunks the model actually saw. The green/red trace came
from testing the app and realizing I needed to separate "retrieved during
search" from "sent to the final answer model."

## Things I Overrode

Claude first leaned toward plain RAG. I overrode that and kept LangGraph because
the weak-retrieval rewrite branch felt like a real product behavior, not just
extra framework use.

Claude also suggested an agent/tool loop at one point. I rejected that because
the decision is deterministic: compare the top rerank score to a threshold. A
graph is easier to explain and easier to debug.

I kept FAISS in memory instead of adding persistence. For this assignment, fast
upload-and-ask behavior mattered more than a database-like knowledge base.

I kept OCR out. It would be useful, but it would add heavy dependencies and a
lot of extra failure modes for a small timeboxed build.

## What I Found While Testing

The biggest limitation I spotted myself was compound cross-document questions.
Simple questions worked well, and two-document comparisons often worked, but
questions like "answer X from one document and Y from another" can fail when one
term dominates the embedding search.

For example, a rare token like a character name can pull retrieval strongly
toward one source and starve the other part of the question. I tried a
per-source cap to balance the final chunks. It helped when both topics were
already in the candidate pool, but it is not a complete fix, especially for
three-document questions.

The real fix would be question decomposition: split the user's compound question
into smaller sub-questions, retrieve for each one separately, then synthesize.
I called that out in the README as a next step rather than pretending the
current retrieval strategy solves it.

## Testing And Evaluation

I added `eval.py` so there is a way to show the app working without relying only
on the Streamlit demo. The eval indexes the test documents and checks:

- Normal single-document questions.
- Cross-document questions.
- Follow-up questions in one shared chat session.
- Refusal questions where the app should not use outside knowledge.

The eval uses an LLM judge, which is imperfect, but it is better than checking
exact strings. The missing piece is a labeled retrieval eval with expected
source chunks and citation precision.

## What I Would Do Differently

I would write the eval earlier. A lot of the interesting choices here, like the
`0.35` rewrite threshold and the per-source cap, deserve measurement instead of
intuition.

I would also test more rerankers and retrieval stores earlier. FAISS plus the
local cross-encoder is good enough for the assignment, but I would want numbers
before calling it the best choice.

I also would have written the cross-document eval cases earlier. I spent time
on a multi-query cross-doc fix that looked reasonable in theory, but when I ran
the eval it mostly shifted which case failed instead of fixing the underlying
issue. That was a good reminder that "more retrieval" is not automatically
better; measurement beat intuition there.
