# Ditto RTX 5090 Self-Hosted Worker

Fast, zero-moderation talking-head video worker built on **`antgroup/ditto-talkinghead` PyTorch + CUDA 12.8 (`sm_120`)**. Preserves full vertical **2:3 upper-body portraits** (such as `public/avatar/avatar_model_1_seductive.jpg`) via Ditto's `crop_scale=2.3` + `PutBack` compositing.

> **Why PyTorch + CUDA 12.8 instead of TRT 8.6.1?**
> Upstream pre-built `ditto_trt_Ampere_Plus` engines target TensorRT 8.6.1 (Ampere), which fails to run on RTX 5090 Blackwell (`sm_120`). This worker uses the official `ditto_pytorch` checkpoints on PyTorch `cu128`, so it runs natively on **RTX 5090, RTX 4090, L40S, and A100**.

> **Licensing note:** Ditto's code is Apache-2.0, but bundled third-party detector/landmark assets (InsightFace / LivePortrait derivatives) carry non-commercial restrictions. Audit/replace them before commercial launch.

---

## Container Settings

| Setting | Value |
| :--- | :--- |
| **Exposed HTTP Port** | `8080` (`HOST=::` IPv6 dual-stack default for SaladCloud Container Gateway) |
| **Persistent Volume Mount** | `/workspace` (caches ~5 GB PyTorch checkpoints across restarts; optional on ephemeral disks >= 25 GB) |
| **GPU** | **RTX 5090 (32 GB)** recommended (also works on RTX 4090 24 GB / L40S 48 GB) |
| **Startup Probe** | `GET /started` (`200` immediately while HuggingFace downloads weights) |
| **Readiness / Health** | `GET /health` or `GET /ready` (`503` while loading weights, `200` when ready) |
| **Render Endpoint** | `POST /render` (`multipart/form-data`: `portrait`, `audio`, `emotion`, `crop_scale`, `sampling_timesteps`, `seed`) |

### Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `DITTO_WORKER_TOKEN` | *(empty — open)* | Optional Bearer token required on `POST /render` |
| `DITTO_CHECKPOINTS_DIR` | `/workspace/checkpoints` | Persistent HuggingFace download cache |
| `DITTO_SAMPLING_TIMESTEPS` | `15` | Diffusion steps (`10` fastest, `15` balanced, `25+` max smoothness) |
| `DITTO_CROP_SCALE` | `2.3` | Face crop padding factor before `PutBack` onto full 2:3 canvas |
| `HF_TOKEN` | *(optional)* | Only needed if HuggingFace rate-limits downloads |

---

## Deployment Options

### Option A: SaladCloud (Recommended for Adult Roleplay — `~\$0.25–\$0.60/hr`)
SaladCloud explicitly supports lawful adult workloads via opt-in Chef node preferences and post-job container wiping.
1. Pull the pre-built public image:
   `ghcr.io/adairclark-design/ditto-rtx5090:latest`
   (Built automatically via GitHub Actions from `adairclark-design/ditto-rtx5090-worker`.)
2. Create a **Container Group** on SaladCloud:
   - **Image**: `ghcr.io/adairclark-design/ditto-rtx5090:latest`
   - **GPU**: **RTX 5090 (32 GB)** (or RTX 4090 24 GB)
   - **Resources**: `4` vCPU, `16 GB` RAM, `>= 25 GB` container storage
   - **Networking**: Container Gateway enabled on port `8080` (binds IPv6 dual-stack via `HOST=::` by default)
   - **Startup Probe**: `GET /started` on port `8080`
   - **Readiness Probe**: `GET /health` on port `8080` (also aliased at `GET /ready`)
   - **Env vars**: `DITTO_WORKER_TOKEN=<long-random-secret>` and `DITTO_SAMPLING_TIMESTEPS=15`
   - Enable **Adult workload preferences** if required by your content tier.
3. Wait for `GET https://<salad-url>/health` to return `{"status":"ready",...}`.

### Option B: RunPod Pod / Load-Balanced Serverless (`~\$0.69–\$1.39/hr`)
> Note: RunPod's formal ToS prohibits graphic adult/pornographic content — use RunPod for suggestive/SFW workloads only.
1. Build & push the Docker image (or attach this repo folder via RunPod GitHub integration).
2. Create a **Pod** (or Load-Balanced Serverless endpoint) with:
   - GPU: **RTX 5090** (or RTX 4090)
   - Expose HTTP port: `8080`
   - Mount Volume: `/workspace` (20 GB+)
   - Env vars: `DITTO_WORKER_TOKEN=<long-random-secret>`

---

## Connect to Your Local `/avatar` App

Add these to `/Users/adairclark/Documents/AB/.env`:

```env
DITTO_WORKER_URL=https://<your-worker-url>
DITTO_WORKER_TOKEN=<same-secret-token>
DITTO_SAMPLING_TIMESTEPS=15
DITTO_CROP_SCALE=2.3
```

Restart the FastAPI backend (`uvicorn api.main:app --host 127.0.0.1 --port 8000`), refresh `http://localhost:3001/avatar`, and select **`⚡ Ditto RTX 5090 (~25s · Self-Hosted)`** next to **Convert this to Video**.

---

## Smoke Test (Real Workload Check)

```bash
curl -sf "https://<your-worker-url>/health" && echo ""

curl -sf -D - \
  -H "Authorization: Bearer <token>" \
  -F "portrait=@public/avatar/avatar_model_1_seductive.jpg" \
  -F "audio=@/path/to/test_10s.wav" \
  -F "emotion=playful" \
  -F "sampling_timesteps=15" \
  "https://<your-worker-url>/render" \
  -o /tmp/ditto_test.mp4
```

Check response headers: `X-Render-Ms`, `X-Audio-Duration`, `X-RTF`, and `X-GPU-Name`.
