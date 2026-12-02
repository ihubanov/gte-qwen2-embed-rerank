"""
Front server on :8080 for a combined embeddings + reranker slice.

- POST /rerank            -> handled LOCALLY by a bge-reranker-v2-m3 cross-encoder (TEI-style contract)
- POST /v1/rerank         -> same (alias)
- everything else         -> transparently reverse-proxied to the vLLM embedder on :8000
                            (/v1/embeddings, /v1/models, /health, ...). Byte passthrough, so the
                            embedding vectors are exactly what vLLM returns -- no change vs the
                            standalone embedder image.

The embedder is the inherited, unchanged vLLM server; this file only ADDS the reranker and fronts
both behind the single platform traffic port (:8080). Nothing here touches the embedding math.
"""
import os, asyncio, json
from typing import List, Optional

import httpx
import torch
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification

EMBED_UPSTREAM = os.environ.get("EMBED_UPSTREAM", "http://127.0.0.1:8000")
RERANK_MODEL_PATH = os.environ.get("RERANK_MODEL_PATH", "/models/bge-reranker-v2-m3")
RERANK_MAX_LEN = int(os.environ.get("RERANK_MAX_LEN", "512"))
RERANK_DEVICE = os.environ.get("RERANK_DEVICE", "cuda")
RERANK_DTYPE = os.environ.get("RERANK_DTYPE", "float16")

app = FastAPI()
_state = {"tok": None, "model": None, "ready": False}
_client: Optional[httpx.AsyncClient] = None


@app.on_event("startup")
async def _startup():
    global _client
    _client = httpx.AsyncClient(base_url=EMBED_UPSTREAM, timeout=120.0)
    dtype = getattr(torch, RERANK_DTYPE, torch.float16)
    tok = AutoTokenizer.from_pretrained(RERANK_MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL_PATH, torch_dtype=dtype)
    model = model.to(RERANK_DEVICE).eval()
    _state["tok"], _state["model"] = tok, model
    # Warm the CUDA kernels BEFORE reporting ready, so the first real /rerank call is fast
    # (SAGE's rerank timeout is ~2s; a cold first forward can take many seconds).
    try:
        for _ in range(2):
            _score("warmup query", ["warmup candidate one", "warmup candidate two", "warmup candidate three"])
        print("[app] reranker warmup done", flush=True)
    except Exception as e:
        print(f"[app] reranker warmup failed (non-fatal): {e}", flush=True)
    _state["ready"] = True
    print(f"[app] reranker loaded: {RERANK_MODEL_PATH} dtype={RERANK_DTYPE} device={RERANK_DEVICE}", flush=True)


class RerankRequest(BaseModel):
    query: str
    texts: Optional[List[str]] = None
    documents: Optional[List[str]] = None  # accept either key
    raw_scores: bool = False
    return_text: bool = False
    truncate: bool = True
    top_n: Optional[int] = None


@torch.no_grad()
def _score(query: str, texts: List[str]) -> List[float]:
    tok, model = _state["tok"], _state["model"]
    pairs = [[query, t] for t in texts]
    enc = tok(pairs, padding=True, truncation=True, max_length=RERANK_MAX_LEN, return_tensors="pt")
    enc = {k: v.to(RERANK_DEVICE) for k, v in enc.items()}
    logits = model(**enc).logits.view(-1).float()
    return logits.tolist()


def _sigmoid(x: float) -> float:
    import math
    return 1.0 / (1.0 + math.exp(-x))


@app.post("/rerank")
@app.post("/v1/rerank")
async def rerank(req: RerankRequest):
    if not _state["ready"]:
        return JSONResponse({"error": "reranker not ready"}, status_code=503)
    texts = req.texts if req.texts is not None else (req.documents or [])
    if not texts:
        return JSONResponse({"error": "no texts/documents provided"}, status_code=422)
    logits = await asyncio.to_thread(_score, req.query, texts)
    scores = logits if req.raw_scores else [_sigmoid(x) for x in logits]
    out = [{"index": i, "score": s} for i, s in enumerate(scores)]
    out.sort(key=lambda r: r["score"], reverse=True)
    if req.return_text:
        for r in out:
            r["text"] = texts[r["index"]]
    if req.top_n is not None:
        out = out[: req.top_n]
    return JSONResponse(out)


@app.get("/health")
async def health():
    if not _state["ready"]:
        return JSONResponse({"status": "loading-reranker"}, status_code=503)
    try:
        r = await _client.get("/health")
        if r.status_code == 200:
            return JSONResponse({"status": "ok"}, status_code=200)
        return JSONResponse({"status": "embedder-unhealthy", "code": r.status_code}, status_code=503)
    except Exception as e:
        return JSONResponse({"status": "embedder-unreachable", "detail": str(e)[:120]}, status_code=503)


# ---- transparent reverse proxy for everything else (embeddings, models, etc.) ----
@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
async def proxy(path: str, request: Request):
    body = await request.body()
    headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}
    url = "/" + path
    if request.url.query:
        url += "?" + request.url.query
    r = await _client.request(request.method, url, content=body, headers=headers)
    resp_headers = {k: v for k, v in r.headers.items() if k.lower() not in ("content-length", "transfer-encoding", "connection")}
    return Response(content=r.content, status_code=r.status_code, headers=resp_headers,
                    media_type=r.headers.get("content-type"))
