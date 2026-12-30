"""Self-hosted Ditto TalkingHead FastAPI worker for RTX 5090 (CUDA 12.8 PyTorch).

Contract:
  GET  /health  -> 503 {"status": "loading"} until StreamSDK is warm, then 200 {"status": "ready", ...}
  POST /render  -> multipart/form-data (portrait, audio, emotion, crop_scale, sampling_timesteps, seed)
                   returns video/mp4 with X-Render-Ms, X-Audio-Duration, X-RTF, X-GPU-Name headers.

Optional Bearer auth: set DITTO_WORKER_TOKEN in the worker environment.
This module is intentionally safe to import locally without torch/GPU/ditto installed.
"""
from __future__ import annotations

import asyncio
import hmac
import math
import os
import subprocess
import tempfile
import threading
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response

MAX_PORTRAIT_BYTES = 25 * 1024 * 1024
MAX_AUDIO_BYTES = 50 * 1024 * 1024

# Maps every app Emotion value (plus legacy aliases) to Ditto's 0..7 ECS emotion IDs.
EMOTION_TO_EMO: dict[str, int] = {
    "angry": 0,
    "annoyed": 7,
    "concerned": 2,
    "joyful": 3,
    "warm": 3,
    "playful": 3,
    "happy": 3,
    "calm": 4,
    "serious": 4,
    "bored": 4,
    "sad": 5,
    "disappointed": 5,
}

_state: dict[str, Any] = {
    "ready": False,
    "error": None,
    "sdk": None,
    "gpu_name": "unknown",
    "loaded_at": None,
}
_render_lock = asyncio.Lock()


def _verify_auth(authorization: str | None) -> None:
    expected = os.getenv("DITTO_WORKER_TOKEN", "").strip()
    if not expected:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    supplied = authorization[len("Bearer "):].strip()
    if not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Invalid Bearer token")


def _audio_duration_seconds(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as w:
        frames = w.getnframes()
        rate = w.getframerate()
        if rate <= 0:
            raise ValueError("Invalid WAV sample rate")
        return frames / float(rate)


def _load_sdk_blocking() -> None:
    try:
        from download_models import ensure_checkpoints
        import torch
        from stream_pipeline_offline import StreamSDK

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        _state["gpu_name"] = gpu_name

        cfg_pkl, data_root = ensure_checkpoints()
        sdk = StreamSDK(str(cfg_pkl), str(data_root))
        _state["sdk"] = sdk
        _state["ready"] = True
        _state["error"] = None
        _state["loaded_at"] = time.time()
        print(f"[ditto-worker] Ready on {gpu_name} (data_root={data_root})")
    except Exception as exc:
        _state["error"] = str(exc)
        _state["ready"] = False
        print(f"[ditto-worker] Startup failed: {exc}")


def _render_blocking(
    portrait_path: Path,
    audio_path: Path,
    out_mp4: Path,
    *,
    emo: int,
    crop_scale: float,
    sampling_timesteps: int,
    seed: int,
) -> tuple[float, int]:
    import librosa
    import numpy as np
    import torch

    sdk = _state["sdk"]
    if sdk is None:
        raise RuntimeError("Ditto StreamSDK is not loaded")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="ditto-run-") as tmp:
        raw_out = Path(tmp) / "raw.mp4"
        sdk.setup(
            str(portrait_path),
            str(raw_out),
            crop_scale=crop_scale,
            crop_vx_ratio=0.0,
            crop_vy_ratio=-0.125,
            crop_flag_do_rot=True,
            emo=emo,
            sampling_timesteps=sampling_timesteps,
            flag_stitching=True,
            relative_d=True,
            max_size=1920,
        )
        audio, _sr = librosa.core.load(str(audio_path), sr=16000)
        num_f = max(1, math.ceil(len(audio) / 16000.0 * 25.0))
        sdk.setup_Nd(N_d=num_f, fade_in=-1, fade_out=-1, ctrl_info={})

        if sdk.online_mode:
            chunksize = (3, 5, 2)
            padded = np.concatenate([np.zeros((chunksize[0] * 640,), dtype=np.float32), audio], 0)
            split_len = int(sum(chunksize) * 0.04 * 16000) + 80
            for i in range(0, len(padded), chunksize[1] * 640):
                chunk = padded[i:i + split_len]
                if len(chunk) < split_len:
                    chunk = np.pad(chunk, (0, split_len - len(chunk)), mode="constant")
                sdk.run_chunk(chunk, chunksize)
        else:
            aud_feat = sdk.wav2feat.wav2feat(audio)
            sdk.audio2motion_queue.put(aud_feat)
        sdk.close()

        tmp_vid = Path(sdk.tmp_output_path)
        cmd = [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
            "-i", str(tmp_vid),
            "-i", str(audio_path),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "17",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            "-ar", "24000",
            "-ac", "1",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True)

    render_ms = round((time.monotonic() - t0) * 1000)
    duration = _audio_duration_seconds(audio_path)
    return duration, render_ms


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("DITTO_SKIP_AUTO_LOAD", "").strip() not in {"1", "true", "yes"}:
        thread = threading.Thread(target=_load_sdk_blocking, daemon=True)
        thread.start()
    yield


app = FastAPI(title="Ditto RTX 5090 Worker", version="1.0.0", lifespan=lifespan)


@app.get("/started")
async def started() -> JSONResponse:
    return JSONResponse(
        status_code=200,
        content={"status": "started", "engine": "ditto-pytorch-cuda128"},
    )


@app.get("/ready")
async def ready() -> JSONResponse:
    return await health()


@app.get("/health")
async def health() -> JSONResponse:
    if _state["ready"]:
        return JSONResponse(
            status_code=200,
            content={
                "status": "ready",
                "engine": "ditto-pytorch-cuda128",
                "gpu": _state["gpu_name"],
                "loaded_at": _state["loaded_at"],
            },
        )
    if _state["error"]:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "error": _state["error"]},
        )
    return JSONResponse(
        status_code=503,
        content={"status": "loading", "engine": "ditto-pytorch-cuda128"},
    )


@app.post("/render")
async def render(
    portrait: UploadFile = File(...),
    audio: UploadFile = File(...),
    emotion: str = Form("calm"),
    crop_scale: float = Form(float(os.getenv("DITTO_CROP_SCALE", "2.3"))),
    sampling_timesteps: int = Form(int(os.getenv("DITTO_SAMPLING_TIMESTEPS", "15"))),
    seed: int = Form(42),
    authorization: str | None = Header(default=None),
) -> Response:
    _verify_auth(authorization)
    if not _state["ready"]:
        raise HTTPException(status_code=503, detail="Worker is still loading model weights")

    portrait_bytes = await portrait.read()
    audio_bytes = await audio.read()
    if not portrait_bytes or len(portrait_bytes) > MAX_PORTRAIT_BYTES:
        raise HTTPException(status_code=400, detail="Portrait image missing or exceeds 25 MB")
    if not audio_bytes or len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=400, detail="Audio file missing or exceeds 50 MB")

    emo = EMOTION_TO_EMO.get(emotion.strip().lower(), 4)
    crop = max(1.5, min(3.5, float(crop_scale)))
    steps = max(5, min(50, int(sampling_timesteps)))

    with tempfile.TemporaryDirectory(prefix="ditto-req-") as workdir:
        work = Path(workdir)
        suffix = Path(portrait.filename or "portrait.jpg").suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
            suffix = ".jpg"
        p_path = work / f"portrait{suffix}"
        a_path = work / "speech.wav"
        o_path = work / "out.mp4"
        p_path.write_bytes(portrait_bytes)
        a_path.write_bytes(audio_bytes)

        async with _render_lock:
            try:
                duration, render_ms = await asyncio.to_thread(
                    _render_blocking,
                    p_path,
                    a_path,
                    o_path,
                    emo=emo,
                    crop_scale=crop,
                    sampling_timesteps=steps,
                    seed=int(seed),
                )
            except subprocess.CalledProcessError as exc:
                raise HTTPException(status_code=500, detail=f"FFmpeg mux failed: {exc}") from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Render failed: {exc}") from exc

        mp4_bytes = o_path.read_bytes()

    rtf = round((render_ms / 1000.0) / max(duration, 0.01), 3)
    return Response(
        content=mp4_bytes,
        media_type="video/mp4",
        headers={
            "X-Render-Ms": str(render_ms),
            "X-Audio-Duration": f"{duration:.3f}",
            "X-RTF": str(rtf),
            "X-GPU-Name": str(_state["gpu_name"]),
        },
    )


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "::")
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run(app, host=host, port=port)
