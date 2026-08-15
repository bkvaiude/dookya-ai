# 🛠️ SETUP GUIDE — Dookya AI Learning Environment

> **Read this once before starting any phase.**  
> Every phase assumes this environment is already working.

---

## Your Stack

| Component | Tool | Version |
|---|---|---|
| Language | Python | 3.10 |
| Environment | `pipenv` | latest |
| Embeddings | `sentence-transformers` + `BAAI/bge-m3` | 5.6.0 |
| Vector DB | `qdrant-client` + Qdrant Docker | 1.18.0 |
| LLM | `qwen3:8b` via Ollama | 0.6.2 |
| GPU | CUDA 12.4 (RTX 3050) | PyTorch 2.6.0 |

---

## Step 1 — One-Time Python Environment Setup

> Do this **once** when you clone the repo. Never again.

```bash
# Clone the repo (if not done yet)
cd ~/projects/highguts
git clone <repo-url> dookya-ai
cd dookya-ai

# Create the pipenv virtualenv and install all dependencies
pipenv install -r requirements.txt

# Verify
pipenv run python --version         # should print Python 3.10.x
pipenv run python -c "import sentence_transformers, qdrant_client, ollama; print('✅ all packages ok')"
```

**Expected output:**
```
Python 3.10.x
✅ all packages ok
```

---

## Step 2 — Start Qdrant (Docker)

> Required for Phase 1 M4+ and all later phases.

```bash
# Start Qdrant in the background
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant

# Check it's running
curl -s http://localhost:6333/collections | python3 -m json.tool
```

**Expected output:** `{"result": {"collections": []}, "status": "ok", ...}`

**Qdrant dashboard:** http://localhost:6333/dashboard

> 💡 If you reboot your machine, restart Qdrant with:
> ```bash
> docker start qdrant
> ```

---

## Step 3 — Start Ollama + Pull Qwen3

> Required for Phase 1 M6+ and all later phases.

```bash
# Pull the model (one-time, ~5GB download)
ollama pull qwen3:8b

# Start the Ollama server (keep this terminal open, or run in background)
ollama serve

# In another terminal, verify:
curl -s http://localhost:11434/api/tags | python3 -c "import sys,json; models=json.load(sys.stdin)['models']; print('✅ Models:', [m['name'] for m in models])"
```

**Expected output:** `✅ Models: ['qwen3:8b']`

---

## Step 4 — BGE-M3 Model Download

> Required for Phase 1 M3+ (embedding model, ~2.4GB).
> Downloads automatically on first run of any embedding example.

```bash
# Pre-download BGE-M3 (optional but avoids surprise wait during milestone)
pipenv run python -c "
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('BAAI/bge-m3')
vec = model.encode(['test'], normalize_embeddings=True)
print(f'✅ BGE-M3 ready — vector dim: {vec.shape[1]}')
"
```

**Expected output:** `✅ BGE-M3 ready — vector dim: 1024`

---

## Step 5 — Verify Everything Together

Run this health check before starting any phase:

```bash
pipenv run python docs/healthcheck.py
```

Expected output:
```
🏥 Dookya AI Health Check
  ✅ Python 3.10
  ✅ sentence-transformers 5.6.0
  ✅ qdrant-client 1.18.0
  ✅ ollama 0.6.2
  ✅ Qdrant reachable at localhost:6333
  ✅ Ollama reachable at localhost:11434
  ✅ qwen3:8b model available
  ✅ BGE-M3 embeddings working (dim=1024)

All systems go! 🚀
```

---

## How to Run Any Example

All examples are run the same way from the **project root**:

```bash
# Pattern:
pipenv run python docs/<phase-folder>/<milestone-folder>/example.py

# Examples:
pipenv run python docs/phase-1-rag-foundations/milestone-1-data-ingestion/example.py
pipenv run python docs/phase-2-advanced-retrieval/milestone-1-metadata-filtering/example.py
pipenv run python docs/phase-5-memory/milestone-1-conversation-buffer/example.py
```

> ⚠️ Always run from the **project root** (`dookya-ai/`), not from inside the milestone folder.  
> The `sys.path` in each file is set relative to the project root.

---

## Per-Phase Prerequisites

| Phase | Needs Qdrant | Needs Ollama | Needs BGE-M3 | First milestone that needs it |
|---|---|---|---|---|
| Phase 1 | From M4 | From M6 | From M3 | M3: embeddings |
| Phase 2 | ✅ All | ✅ All | ✅ All | Start of phase |
| Phase 3 | ✅ All | ✅ All | ✅ All | Start of phase |
| Phase 4 | ✅ All | ✅ All | ✅ All | Start of phase |
| Phase 5 | ✅ All | ✅ All | ✅ All | Start of phase |

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'shared'`
```bash
# Always run from the project root, not from inside the folder
cd ~/projects/highguts/dookya-ai
pipenv run python docs/phase-5-memory/milestone-1-conversation-buffer/example.py
```

### `Connection refused` on Qdrant
```bash
docker ps | grep qdrant       # check if container is running
docker start qdrant           # if it stopped
```

### `Connection refused` on Ollama (port 11434)
```bash
ollama serve                  # start in a terminal
# OR background it:
nohup ollama serve &> /tmp/ollama.log &
```

### BGE-M3 downloading every time
```bash
# Check cache is set
echo $HF_HUB_CACHE            # should point to ~/.cache/huggingface
export HF_HUB_OFFLINE=1       # use offline mode once downloaded
```

### CUDA out of memory
```bash
# Running BGE-M3 + Qwen3 simultaneously needs ~6GB VRAM
# Close other GPU processes first:
nvidia-smi                     # check who's using GPU
```
