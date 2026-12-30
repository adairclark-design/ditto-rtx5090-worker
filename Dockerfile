# Self-hosted Ditto TalkingHead worker for RTX 5090 (Blackwell sm_120 / CUDA 12.8)
# Uses official PyTorch checkpoints (digital-avatar/ditto-talkinghead) rather than
# legacy TensorRT 8.6.1 Ampere engines, so it runs natively on RTX 5090, 4090, L40S, and A100.
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

LABEL org.opencontainers.image.source="https://github.com/adairclark-design/ditto-rtx5090-worker"
LABEL org.opencontainers.image.description="Self-hosted Ditto TalkingHead RTX 5090 (CUDA 12.8 / PyTorch) worker"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/opt/ditto:/app \
    HOST=:: \
    PORT=8080 \
    DITTO_CHECKPOINTS_DIR=/workspace/checkpoints \
    DITTO_SAMPLING_TIMESTEPS=15 \
    DITTO_CROP_SCALE=2.3

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3-dev \
    python3.10-distutils \
    build-essential \
    ffmpeg \
    git \
    libgl1 \
    libglib2.0-0 \
    libsndfile1 \
    curl \
    ca-certificates \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && ln -sf /usr/bin/python3.10 /usr/bin/python3 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --upgrade pip setuptools wheel

# PyTorch built for CUDA 12.8 (native Blackwell sm_120 support)
RUN python3 -m pip install \
    torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu128

# Ditto PyTorch inference + FastAPI worker runtime
RUN python3 -m pip install \
    onnxruntime-gpu \
    mediapipe \
    cython \
    einops \
    pyyaml \
    pillow \
    librosa \
    soundfile \
    opencv-python-headless \
    scikit-image \
    scipy \
    imageio \
    imageio-ffmpeg \
    filetype \
    tqdm \
    "numpy<2.2" \
    huggingface_hub \
    fastapi \
    "uvicorn[standard]" \
    python-multipart \
    pydantic

# Clone official antgroup/ditto-talkinghead inference code
RUN git clone --depth 1 https://github.com/antgroup/ditto-talkinghead.git /opt/ditto

RUN sed -i 's/-march=native/-march=x86-64-v2/g' /opt/ditto/core/utils/blend/blend.pyxbld && \
    python3 -c "import sys; sys.path.insert(0, '/opt/ditto'); from core.utils.blend import blend_images_cy; from stream_pipeline_offline import StreamSDK; print('Ditto imports + Cython blend OK')"

# MediaPipe FaceLandmarker headless EGL/GLES runtime libraries (placed after PyTorch to preserve layer cache)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libegl1 \
    libgles2 \
    libglx-mesa0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -c "import ctypes, mediapipe as mp; ctypes.CDLL('libEGL.so.1'); ctypes.CDLL('libGLESv2.so.2'); from mediapipe.tasks.python import vision, BaseOptions; print('MediaPipe + libEGL/libGLESv2 OK')"

WORKDIR /app
COPY download_models.py server.py /app/

RUN DITTO_SKIP_AUTO_LOAD=1 python3 -c "import server; print('Worker server import OK')"

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -sf http://[::1]:8080/health || curl -sf http://127.0.0.1:8080/health || exit 1

CMD ["python3", "/app/server.py"]
