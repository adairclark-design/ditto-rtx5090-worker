"""Download only the PyTorch checkpoints needed by Ditto on RTX 5090 (CUDA 12.8).

Skips the ~10 GB of legacy TensorRT 8.6.1 / raw ONNX folders so startup is fast
and works on persistent volumes (/workspace/checkpoints) or container-local disk.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ID = "digital-avatar/ditto-talkinghead"
REQUIRED_CFG = Path("ditto_cfg/v0.4_hubert_cfg_pytorch.pkl")
REQUIRED_MODEL = Path("ditto_pytorch/models/lmdm_v0.4_hubert.pth")
ALLOW_PATTERNS = [
    "ditto_cfg/v0.4_hubert_cfg_pytorch.pkl",
    "ditto_pytorch/**",
]


def resolve_checkpoints_dir() -> Path:
    preferred = Path(os.getenv("DITTO_CHECKPOINTS_DIR", "/workspace/checkpoints"))
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        probe = preferred / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return preferred
    except OSError:
        fallback = Path("/app/checkpoints")
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def ensure_checkpoints() -> tuple[Path, Path]:
    """Return (cfg_pkl_path, data_root_path), downloading from HuggingFace if missing."""
    target = resolve_checkpoints_dir()
    cfg_path = target / REQUIRED_CFG
    model_path = target / REQUIRED_MODEL
    data_root = target / "ditto_pytorch"

    if cfg_path.is_file() and model_path.is_file():
        return cfg_path, data_root

    from huggingface_hub import snapshot_download

    token = os.getenv("HF_TOKEN", "").strip() or None
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=str(target),
        allow_patterns=ALLOW_PATTERNS,
        token=token,
    )
    if not cfg_path.is_file() or not model_path.is_file():
        raise RuntimeError(
            f"Ditto PyTorch checkpoints missing after download into {target}."
        )
    return cfg_path, data_root


if __name__ == "__main__":
    cfg, root = ensure_checkpoints()
    print(f"Ditto checkpoints ready: cfg={cfg} data_root={root}")
