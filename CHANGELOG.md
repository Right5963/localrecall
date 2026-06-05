# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/).

## [0.1.0] - 2026-06-06
### Added
- Initial release: fully local, GPU-powered hybrid memory search server for LLM agents.
- Hybrid retrieval: FAISS dense vectors + BM25 lexical, fused with Reciprocal Rank Fusion (RRF).
- Local cross-encoder reranking (`bge-reranker-v2-m3`, lazy-loaded, OOM-safe).
- MMR diversity filter to de-duplicate near-identical results.
- Weibull time-decay with 3-tier promotion (Peripheral / Working / Core).
- Bilingual tokenization (English + Japanese bigrams) for BM25.
- OpenAI-compatible `POST /v1/embeddings` and `POST /v1/search`.
- Obsidian wikilink graph expansion (`POST /v1/graph/expand`).
- Incremental re-indexing via filesystem watcher.
- Environment-variable configuration (`INDEX_PATHS`, `OBSIDIAN_PATHS`, `EMBEDDING_PORT`, `EMBEDDING_AUTH_TOKEN`, `EMBEDDING_MODEL`).
