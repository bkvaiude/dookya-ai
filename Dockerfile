# =============================================================================
# dookya-ai — Dockerfile
# =============================================================================
#
# Base: Official PyTorch image with CUDA 12.4 + cuDNN 9
#   → torch 2.6.0 pre-installed  (fixes: torch.load security restriction)
#   → CUDA 12.4 runtime included (fixes: driver mismatch, works with 12.7+)
#   → No manual PyTorch pip install needed (fixes: wrong cu130/cu121 version)
#
# What we learned from Phase 1 issues:
#   ❌ Problem: torch 2.12.1+cu130 required CUDA 13.0 driver
#   ✅ Fix:     pytorch/pytorch:2.6.0-cuda12.4 works with any CUDA 12.4+ driver
#
#   ❌ Problem: torch 2.5.1 blocked torch.load (security patch in 2.6)
#   ✅ Fix:     Base image ships torch 2.6.0 — no restriction
#
#   ❌ Problem: HF Hub downloads bge-m3 on every fresh container
#   ✅ Fix:     Mount ~/.cache/huggingface as a volume (see docker-compose.yml)
#
# =============================================================================

FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

# ---------------------------------------------------------------------------
# System deps
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Python deps (torch already in base image — NOT in requirements.txt)
# ---------------------------------------------------------------------------
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# HuggingFace: use local cache only (no re-downloads inside container)
# Override HF_HUB_OFFLINE=0 at runtime if you need to pull new models.
# ---------------------------------------------------------------------------
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1

# ---------------------------------------------------------------------------
# Copy project source
# ---------------------------------------------------------------------------
COPY . .

# Default command: run the Phase 1 full RAG pipeline example
CMD ["python", "docs/phase-1-rag-foundations/milestone-7-full-rag-pipeline/example.py"]
