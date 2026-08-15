"""
docs/healthcheck.py
====================
Run this before starting any phase to verify all services are working.

Usage:
    pipenv run python docs/healthcheck.py
"""

import sys
import subprocess
import importlib.util


def check(label: str, ok: bool, detail: str = ""):
    icon = "✅" if ok else "❌"
    msg  = f"  {icon} {label}"
    if detail:
        msg += f"  ({detail})"
    print(msg)
    return ok


def check_import(pkg: str, attr: str = None, version_attr: str = "__version__") -> tuple[bool, str]:
    """Try to import a package and return (ok, version)."""
    try:
        mod = importlib.import_module(pkg)
        ver = getattr(mod, version_attr, "?")
        if attr:
            getattr(mod, attr)
        return True, ver
    except Exception as e:
        return False, str(e)


def check_url(url: str, timeout: int = 3) -> tuple[bool, str]:
    """Check if a URL is reachable."""
    try:
        import urllib.request
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return True, f"HTTP {r.status}"
    except Exception as e:
        return False, str(e)


def main():
    print("\n🏥 Dookya AI Health Check")
    print("  " + "─" * 50)

    all_ok = True

    # ── Python version ─────────────────────────────────────────────────────────
    ver = sys.version_info
    ok  = ver.major == 3 and ver.minor == 10
    all_ok &= check(f"Python {ver.major}.{ver.minor}.{ver.micro}", ok,
                    "need 3.10" if not ok else "")

    # ── Python packages ────────────────────────────────────────────────────────
    for pkg, display, needed_ver in [
        ("sentence_transformers", "sentence-transformers", "5.6.0"),
        ("qdrant_client",         "qdrant-client",         "1.18.0"),
        ("ollama",                "ollama",                "0.6.2"),
    ]:
        ok, ver_str = check_import(pkg)
        version_note = f"v{ver_str}" if ok else ver_str
        all_ok &= check(f"{display} {needed_ver}", ok, version_note)

    # ── Qdrant service ─────────────────────────────────────────────────────────
    print()
    ok, detail = check_url("http://localhost:6333/collections")
    all_ok &= check("Qdrant reachable at localhost:6333", ok,
                    detail if not ok else "docker container running")
    if not ok:
        print("     → Fix: docker start qdrant")
        print("     → Or:  docker run -d --name qdrant -p 6333:6333 qdrant/qdrant")

    # ── Ollama service ─────────────────────────────────────────────────────────
    ok, detail = check_url("http://localhost:11434/api/tags")
    all_ok &= check("Ollama reachable at localhost:11434", ok,
                    detail if not ok else "server running")
    if not ok:
        print("     → Fix: ollama serve")

    # ── Qwen3 model ───────────────────────────────────────────────────────────
    if ok:  # only check if Ollama is up
        try:
            import json, urllib.request
            with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as r:
                data   = json.loads(r.read())
                models = [m["name"] for m in data.get("models", [])]
                has_qwen = any("qwen3:8b" in m for m in models)
            all_ok &= check("qwen3:8b model available", has_qwen,
                            f"found: {models}" if not has_qwen else "")
            if not has_qwen:
                print("     → Fix: ollama pull qwen3:8b")
        except Exception as e:
            all_ok &= check("qwen3:8b model available", False, str(e))

    # ── BGE-M3 embeddings ─────────────────────────────────────────────────────
    print()
    print("  Checking BGE-M3 (may take a few seconds)…")
    try:
        import os
        os.environ.setdefault("HF_HUB_OFFLINE", "0")
        from sentence_transformers import SentenceTransformer
        import numpy as np
        model = SentenceTransformer("BAAI/bge-m3")
        vec   = model.encode(["health check"], normalize_embeddings=True)
        dim   = vec.shape[1]
        ok    = dim == 1024
        all_ok &= check("BGE-M3 embeddings working", ok, f"dim={dim}")
        if not ok:
            print(f"     → Expected dim=1024, got {dim}")
    except Exception as e:
        all_ok &= check("BGE-M3 embeddings working", False, str(e))
        print("     → Fix: pipenv run python -c \"from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3')\"")

    # ── GPU (optional) ────────────────────────────────────────────────────────
    print()
    try:
        import torch
        cuda_ok  = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "none"
        check("CUDA GPU available", cuda_ok, gpu_name)
        if not cuda_ok:
            print("     ℹ️  GPU not required but recommended — CPU will be slower")
    except ImportError:
        check("CUDA GPU check", False, "torch not installed (optional)")

    # ── Final verdict ──────────────────────────────────────────────────────────
    print()
    print("  " + "─" * 50)
    if all_ok:
        print("  All systems go! 🚀")
        print("  Start learning: docs/phase-1-rag-foundations/milestone-1-data-ingestion/")
    else:
        print("  ❌ Some checks failed — fix the issues above before starting.")
        print("  📖 See docs/SETUP.md for detailed instructions.")
    print()


if __name__ == "__main__":
    main()
