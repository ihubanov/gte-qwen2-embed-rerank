#!/usr/bin/env python3
"""
Entrypoint for the combined embeddings + reranker slice.

Launches the INHERITED vLLM embedder with the EXACT same arguments as the standalone
gte-qwen2-a2match image, changing only:
  - --port 8080 -> 8000            (freed so the front app can own :8080)
  - --gpu-memory-utilization 0.9 -> EMBED_GPU_UTIL (default 0.6)
       memory RESERVATION only; it does not change the embedding vectors. Lowered so the
       small reranker has headroom on the shared MIG slice.
Everything else about the embedder is byte-identical, so its output must match the live
endpoint (verified by an external parity test before any cutover).

Then runs the FastAPI front app on :8080 (reranker + transparent embed proxy).
If either process exits, tear both down so the platform restarts the container.
"""
import os, sys, signal, subprocess, time

EMBED_PORT = os.environ.get("EMBED_PORT", "8000")
EMBED_GPU_UTIL = os.environ.get("EMBED_GPU_UTIL", "0.6")
FRONT_PORT = os.environ.get("FRONT_PORT", "8080")

# EXACT inherited embedder command (see image config: ENTRYPOINT), port + util parametrised.
EMBED_CMD = [
    "vllm", "serve", "/models/gte-qwen2-1.5b-instruct",
    "--served-model-name", "gte-Qwen2-1.5B-instruct", "Alibaba-NLP/gte-Qwen2-1.5B-instruct",
    "--trust-remote-code",
    "--runner", "pooling",
    "--convert", "embed",
    "--tensor-parallel-size", "1",
    "--dtype", "bfloat16",
    "--gpu-memory-utilization", EMBED_GPU_UTIL,
    "--host", "127.0.0.1",
    "--port", EMBED_PORT,
]

FRONT_CMD = [
    "uvicorn", "app:app",
    "--host", "0.0.0.0",
    "--port", FRONT_PORT,
    "--workers", "1",
    "--no-access-log",
]

procs = []


def _terminate(*_):
    for p in procs:
        try:
            p.terminate()
        except Exception:
            pass
    t0 = time.time()
    for p in procs:
        try:
            p.wait(timeout=max(0, 10 - (time.time() - t0)))
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
    sys.exit(1)


def main():
    signal.signal(signal.SIGTERM, _terminate)
    signal.signal(signal.SIGINT, _terminate)

    print("[start] launching embedder:", " ".join(EMBED_CMD), flush=True)
    emb = subprocess.Popen(EMBED_CMD, cwd="/app")
    procs.append(emb)

    print("[start] launching front app:", " ".join(FRONT_CMD), flush=True)
    front = subprocess.Popen(FRONT_CMD, cwd="/app")
    procs.append(front)

    # If either exits, bring the whole container down so the platform restarts it clean.
    while True:
        for p, name in ((emb, "embedder"), (front, "front")):
            rc = p.poll()
            if rc is not None:
                print(f"[start] {name} exited rc={rc}; shutting down container", flush=True)
                _terminate()
        time.sleep(3)


if __name__ == "__main__":
    main()
