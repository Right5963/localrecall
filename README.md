# localrecall

[![CI](https://github.com/Right5963/localrecall/actions/workflows/ci.yml/badge.svg)](https://github.com/Right5963/localrecall/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org)
[![license](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)

**A fully local, GPU-powered hybrid memory search server for LLM agents — no external API.**

`localrecall` indexes your notes/markdown/JSONL and serves hybrid semantic + keyword
search over them through an OpenAI-compatible HTTP API. Everything runs on your own
machine: embeddings, reranking, and storage. Nothing is sent to a third party.

It's built for the "give my agent a memory" use case (the space around `claude-mem`,
`mem0`, and RAG sidecars) — but **local-first**: your data never leaves the box, and
there are no per-call API costs.

## Why it's different

Most agent-memory tools call a hosted embedding/rerank API. localrecall does it all locally:

- **Hybrid retrieval** — FAISS (dense vectors) **+** BM25 (lexical), fused with
  Reciprocal Rank Fusion (RRF). Catches both semantic matches and exact-term matches.
- **Local cross-encoder reranking** — `bge-reranker-v2-m3` runs on your GPU (lazy-loaded,
  OOM-safe). No rerank API.
- **MMR diversity filter** — de-duplicates near-identical hits so results aren't redundant.
- **Time-decay + 3-tier promotion** — a Weibull forgetting curve (k=0.8, λ=14d) with
  Peripheral → Working → Core promotion, so frequently-useful memories surface and stale
  ones fade.
- **Bilingual** — ships with a Japanese bigram tokenizer alongside English, so BM25 works
  on CJK text too.
- **OpenAI-compatible** — `POST /v1/embeddings` drops into anything that speaks the OpenAI
  embeddings API.

## Quick start

```bash
pip install -r requirements.txt

# point it at your own folders of .md / .txt / .jsonl files
export INDEX_PATHS="$HOME/notes:$HOME/wiki"     # os.pathsep-separated (use ; on Windows)

python server.py
```

First run downloads the models (`BAAI/bge-m3` + `bge-reranker-v2-m3`) and builds the index.
The server then watches your paths and incrementally re-indexes changed files.

## Configuration (environment variables)

| Variable | Default | Meaning |
| --- | --- | --- |
| `INDEX_PATHS` | `~/notes` | Folders to index (os.pathsep-separated) |
| `OBSIDIAN_PATHS` | = `INDEX_PATHS` | Vault paths for wikilink graph expansion |
| `EMBEDDING_PORT` | `18796` | HTTP port |
| `EMBEDDING_AUTH_TOKEN` | `local-embedding-token` | Bearer token for requests |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Embedding model |
| `HF_HOME` | platform cache | HuggingFace model cache dir |

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/embeddings` | OpenAI-compatible embedding vectors |
| `POST /v1/search` | Hybrid search (`scope`, `top_k`, `min_score`) |
| `POST /v1/graph/expand` | Obsidian wikilink graph expansion |
| `GET /v1/index/status` | Index stats |
| `POST /v1/index/rebuild` | Force a rebuild |
| `GET /health` | Health + tier/reranker status |

```bash
curl -s localhost:18796/v1/search \
  -H "Authorization: Bearer local-embedding-token" \
  -H "Content-Type: application/json" \
  -d '{"query": "how did we fix the auth bug", "top_k": 5}'
```

## How it works

```
query
  ├─ dense: bge-m3 embedding → FAISS top-N
  └─ lexical: tokenize → BM25 top-N
        └─ RRF fuse → cross-encoder rerank (GPU) → MMR diversity → scope filter → results
```

Importance is shaped by path rules + a Weibull time-decay, and entries promote across
Peripheral/Working/Core tiers so what you actually reuse stays near the top.

## Requirements

- Python 3.10+
- An NVIDIA GPU is recommended (CPU works but is slower). VRAM use is capped (~30%).

## Limitations

- The bundled scope/importance rules assume a notes-style folder layout; edit
  `SCOPE_PATH_RULES` / `PATH_IMPORTANCE_RULES` in `server.py` for your own structure.
- Reranking adds latency on first query (model lazy-loads).
- Source comments are partly in Japanese (the project's origin); contributions to
  translate them are welcome.

## License

MIT © Right5963
