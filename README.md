# gte-qwen2-embed-rerank

Combined **embeddings + reranker** serving image for a single GPU (MIG) slice.

Built `FROM` the existing standalone embedder image, so the embedder is **byte-identical** to
production: same vLLM stack, same baked `gte-Qwen2-1.5B-instruct` weights at
`/models/gte-qwen2-1.5b-instruct`, same launch arguments (only the internal port and the GPU
memory-utilisation reservation differ — neither changes the embedding vectors). A parity test
against the live endpoint gates any cutover.

## Endpoints (all on :8080, the platform traffic port)
- `POST /rerank` (and `/v1/rerank`) — **local** bge-reranker-v2-m3 cross-encoder, TEI-style:
  request `{"query": "...", "texts": ["...", ...]}` → `[{"index": i, "score": s}, ...]` sorted desc.
- `POST /v1/embeddings`, `GET /v1/models`, `GET /health`, everything else — **transparently
  proxied** to the inherited vLLM embedder on :8000 (byte passthrough).

## Models (both baked — no download at deploy)
- Embedder: `Alibaba-NLP/gte-Qwen2-1.5B-instruct` (inherited from base image, 1536-dim, L2-normalised, bf16).
- Reranker: `BAAI/bge-reranker-v2-m3` (baked at build time to `/models/bge-reranker-v2-m3`).

## Tunables (env)
`EMBED_GPU_UTIL` (0.6), `EMBED_PORT` (8000), `FRONT_PORT` (8080), `RERANK_MAX_LEN` (512),
`RERANK_DTYPE` (float16), `RERANK_DEVICE` (cuda), `RERANK_MODEL_PATH` (/models/bge-reranker-v2-m3).

## Build
CI (`.github/workflows/build.yml`) → `ghcr.io/ihubanov/gte-qwen2-embed-rerank:v1`.
Two logins: `GHCR_READ_PAT` secret (read:packages) pulls the private base; `GITHUB_TOKEN`
pushes the result. The built image package stays private even though the repo is public.
