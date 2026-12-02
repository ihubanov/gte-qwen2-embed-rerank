# Combined embeddings + reranker slice.
#
# Base = the EXISTING embedder image, unchanged. This inherits the vLLM stack AND the exact
# baked gte-Qwen2-1.5B-instruct weights at /models/gte-qwen2-1.5b-instruct, so the embedder is
# byte-identical to production. We only ADD a bge-reranker-v2-m3 and a small front app.
ARG BASE_IMAGE=ghcr.io/ihubanov/gte-qwen2-a2match:0.18.1
FROM ${BASE_IMAGE}

USER root
WORKDIR /app

# Front-app deps only (torch/transformers already present in the base vLLM image).
RUN pip install --no-cache-dir "fastapi>=0.115" "uvicorn[standard]>=0.30" "httpx>=0.27"

# Bake the reranker weights (public model). HF offline is set in the base; unset just for the pull.
ARG RERANK_REPO=BAAI/bge-reranker-v2-m3
RUN HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python3 -c "\
from huggingface_hub import snapshot_download; \
p=snapshot_download('${RERANK_REPO}', local_dir='/models/bge-reranker-v2-m3'); \
print('reranker downloaded to', p)" \
 && python3 -c "import os; assert os.path.exists('/models/bge-reranker-v2-m3/config.json'), 'reranker weights missing'; print('reranker weights OK')"

COPY app.py start.py /app/
RUN chmod 755 /app/start.py

ENV EMBED_PORT=8000 FRONT_PORT=8080 EMBED_GPU_UTIL=0.6 \
    RERANK_MODEL_PATH=/models/bge-reranker-v2-m3 RERANK_MAX_LEN=512 \
    RERANK_DEVICE=cuda RERANK_DTYPE=float16

EXPOSE 8080
# Override the base image's single-vLLM entrypoint with our supervisor.
ENTRYPOINT []
CMD ["python3", "/app/start.py"]
