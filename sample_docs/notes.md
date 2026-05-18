# Project Aurora — Notes

Project Aurora kicked off on 2025-11-03. Lead engineer: Priya Raman.
Target launch: Q2 2026.

## Stack
- Backend: Go 1.23 with chi router
- Database: Postgres 16, pgvector extension for embeddings
- Frontend: Next.js 15 (App Router), TanStack Query

## Open questions
- Should we self-host the embedding model or call OpenAI? Decision deferred to
  the 2025-12-10 architecture review.
- Rate limiting: 100 req/min/user feels low for power users. Revisit after beta.

## Decisions log
- 2025-11-15: Adopt Postgres over SQLite. Reason: multi-region replication.
- 2025-11-22: Skip GraphQL. Plain REST + JSON. Less ceremony for v1.
