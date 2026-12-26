<p align="center">
  <img src="static/img/logo-banner.png" alt="JalDrishti | Underwater Vision & Maritime Intelligence" width="100%">
</p>

# JalDrishti | Underwater Vision & Maritime Intelligence

**JalDrishti** is an end-to-end underwater computer vision platform that restores color-cast, turbid subsea imagery and video and extracts real-time maritime intelligence — combining **ResNet34 U-Net + Ancuti restoration**, **2-stage marine & diver detection (YOLOE + FathomNet WBF + DFN2B-CLIP/BioCLIP)**, **zero-flicker BoT-SORT + Bi-RNN video tracking**, **MiDaS 2x2 monocular depth topography**, **Dark Channel Prior water optics**, and **Maritime RAG / n8n alerting** behind a unified Flask + Gunicorn API and Consumer/Developer web console.

> **1-Click Deep-Link Demos Built In**: Share direct links on LinkedIn or your portfolio that auto-run any sample immediately:
> - `?sample=subsea_divers` — High green turbidity, diver & seabed survey grid
> - `?sample=barracuda_reef` — Cyan color cast, marine predator identification
> - `?sample=cavern_depth` — Strong monocular depth gradient
> - `?video_sample=subsea_rov_demo` — Zero-flicker video restoration, tracking & dual MP4 export

---

## System Architecture

```mermaid
flowchart LR
    UI["Web Console (static/)<br/>Before/After Scrubber · Telemetry · Batch · Gallery"]
    API["Flask + Gunicorn API (api.py)"]
    ENH["ResNet34 U-Net + Adaptive OpenCV<br/>Color Restoration & Backscatter Removal"]
    DET["Hybrid YOLOv8 Detector<br/>Marine Fauna + Diver + Threat Scoring"]
    DEP["MiDaS Depth Estimator<br/>Monocular Depth & Near/Mid/Far Zones"]
    WQ["Water Optics Engine<br/>Dark Channel Turbidity · Visibility · RGB Attenuation"]

    UI -->|POST /api/enhance| API
    UI -->|POST /api/detect| API
    UI -->|POST /api/depth| API
    UI -->|POST /api/analyze-water| API
    API --> ENH
    API --> DET
    API --> DEP
    API --> WQ
```

---

## Key Capabilities

| Module | Method | Output |
|---|---|---|
| **Image Restoration** | Transfer-learned ResNet34 U-Net + adaptive white balance, CLAHE, backscatter suppression & depth-aware contrast | Restored full-res PNG + Classical OpenCV comparison + PSNR / SSIM / UIQM / UCIQE / EPS |
| **Object Detection & Threat Assessment** | Custom marine YOLOv8 + COCO Diver detector with scene-aware post-processing | Annotated image, class confidence bars, calibrated 0–100 threat score (Green / Yellow / Red) & operator recommendations |
| **Monocular Depth Topography** | `MiDaS_small` (with offline-safe heuristic fallback) | Normalized depth map + Near / Mid / Far zone distribution |
| **Environmental Optics** | Dark Channel Prior turbidity + block-contrast visibility + RGB channel attenuation | Visibility range (m), turbidity index/level, environment classification (`Clear Surface Water`, `Moderate Coastal`, `Highly Turbid`, `Deep Sea`, `Seabed`) |

---

## Quick Start (Reproducible Anywhere)

### Option 1 — Docker Compose (Recommended, Zero Dependency Issues)

```bash
git clone https://github.com/<your-username>/JalDrishti.git
cd JalDrishti
cp .env.example .env
docker compose up --build
```

Open **http://localhost:5500**.

### Option 2 — Local Python (One-Command Script)

**Windows (PowerShell):**
```powershell
.\scripts\run.ps1
# Or specify resource profile & port:
.\scripts\run.ps1 -Profile lite -Port 5500
```

**macOS / Linux:**
```bash
chmod +x scripts/run.sh
./scripts/run.sh
```

**Manual setup:**
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python api.py
```

Open **http://localhost:5500** and click any built-in sample scene or drag-and-drop an underwater image.

---

## Runtime Profiles & Environment Variables

Configure via `.env` (see [`.env.example`](.env.example)):

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `5500` (`7860` in Docker) | HTTP port (`$PORT` is respected automatically on HF Spaces, Render, Railway, Cloud Run) |
| `JALDRISHTI_PROFILE` | `balanced` (`cloud` in Docker) | `cloud` (free/low-RAM cloud: lazy load, YOLOE-11s, BioCLIP off, <=10s/720p video), `lite` (640px single YOLO), `balanced` (default local CPU), `full` (GPU ensemble @ 1280px) |
| `LAZY_LOAD_MODELS` | `false` (`true` in `cloud`) | Defer U-Net/detector weight loading until first inference so container cold starts stay fast |
| `MODEL_PATH` | `outputs/checkpoints/best_model.pth` | Path to trained U-Net checkpoint |
| `MODEL_URL` | *(empty)* | HTTPS URL (e.g. `https://huggingface.co/datasets/Meet-Jain-0170/JalDrishti/resolve/main/best_model.pth`) to auto-download `best_model.pth` on first boot |
| `ENABLE_MIDAS` | `true` | Toggle MiDaS neural depth (`false` uses instant heuristic depth for ultra-low RAM) |

---

## Hosting Live (For Your Website & LinkedIn)

Because JalDrishti runs PyTorch + YOLOv8 + OpenCV, **containerized hosts** (not 250 MB serverless lambdas) are the right fit:

### 1. Render (One-Click Blueprint via `render.yaml` — Recommended)
1. Push this repo to GitHub (`https://github.com/MeetJain0170/Jal`).
2. On [render.com](https://render.com), click **New → Blueprint**, connect your repo, and Render reads [`render.yaml`](render.yaml) automatically (`JALDRISHTI_PROFILE=cloud`, `LAZY_LOAD_MODELS=true`, and `MODEL_URL` pre-wired to your Hugging Face Dataset checkpoint).
3. Optionally set `GEMINI_API_KEY` or `N8N_WEBHOOK_URL` in Render **Environment**.

### 2. Railway / Fly.io / Google Cloud Run
- Connect the GitHub repo directly; all three auto-detect the multi-stage [`Dockerfile`](Dockerfile), inject `$PORT`, and probe `/api/health`.

### 3. Hugging Face Model Hub & Spaces
- Source code and model card are published at [huggingface.co/Meet-Jain-0170/JalDrishti](https://huggingface.co/Meet-Jain-0170/JalDrishti), with checkpoints hosted at [huggingface.co/datasets/Meet-Jain-0170/JalDrishti](https://huggingface.co/datasets/Meet-Jain-0170/JalDrishti).
- If you upgrade to HF PRO, the same [`Dockerfile`](Dockerfile) runs directly as a Docker Space on `PORT=7860`.

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Oceanographic Vision Console UI |
| `/api/health` | `GET` | Instant liveness check (`200 OK`) |
| `/api/status` | `GET` | Model load state, device, parameter count & module availability (`?probe=1` for deep check) |
| `/api/samples` | `GET` | Built-in demo underwater images |
| `/api/enhance` | `POST` | Multipart `image` → Hybrid U-Net + Classical OpenCV outputs + PSNR/SSIM/UIQM/UCIQE/EPS |
| `/api/detect` | `POST` | Multipart `image` → Annotated detections + calibrated threat score & recommendations |
| `/api/depth` | `POST` | Multipart `image` → MiDaS depth map + Near/Mid/Far zone distribution |
| `/api/analyze-water` | `POST` | Multipart `image` → Visibility (m), turbidity index, RGB attenuation, environment class |
| `/api/gallery` | `GET` | List persisted gallery entries |
| `/api/gallery/save` | `POST` | Save enhanced image & metrics to gallery |
| `/api/gallery/clear` | `DELETE` | Clear gallery |

---

## Training & Evaluation (Optional)

Install the optional training packages noted at the bottom of `requirements.txt` (`lightning`, `torchmetrics`, `tensorboard`), then run:

```bash
python train/train.py
python train/evaluate.py
python train/inference.py input.jpg output.png
```

---

## Project Structure

```text
JalDrishti/
├── api.py                    # Flask API server (dev entrypoint: python api.py)
├── wsgi.py                   # Production WSGI entrypoint (gunicorn wsgi:app)
├── config.py                 # Env-driven central configuration & resource profiles
├── enhance.py                # Hybrid ResNet34 U-Net + adaptive OpenCV restoration
├── model_loader.py           # Checkpoint loader with optional MODEL_URL auto-fetch
├── analysis/
│   ├── image_quality.py      # Vectorized PSNR, SSIM, UIQM, UCIQE, EPS
│   ├── threat_analysis.py    # Calibrated 0–100 maritime threat scoring
│   └── water_quality.py      # Dark Channel Prior turbidity, visibility & RGB attenuation
├── depth/
│   └── depth_estimator.py    # MiDaS monocular depth + Near/Mid/Far zone metrics
├── detection/
│   ├── pipeline.py           # 2-stage video-ready detection orchestrator
│   ├── yoloe_detector.py     # YOLOE-11m-Seg + prompt-free safety net
│   ├── species_classifier.py # DFN2B-CLIP gate + BioCLIP marine species ID
│   ├── gemini_segmenter.py   # Optional Gemini 2.5 Flash native segmentation
│   └── contour_extractor.py  # Smooth contour fallback
├── static/
│   ├── index.html            # Oceanographic Vision Console UI
│   ├── css/styles.css        # Design system tokens & responsive layout (see DESIGN.md)
│   ├── js/                   # Modular api.js, ui.js, animation.js
│   └── samples/              # Built-in 1-click demo scenes
├── train/                    # U-Net model definition, dataset, training & CLI inference
├── pipeline/                 # 14-step marine YOLO dataset & training pipeline
├── scripts/                  # Cross-platform local runners (run.ps1, run.sh)
├── Dockerfile                # Production Gunicorn container (HF Spaces / Render / Docker)
├── docker-compose.yml        # Local one-command container orchestration
├── render.yaml               # One-click Render deployment blueprint
├── .env.example              # Safe env var template (copy to .env locally)
├── requirements.txt          # Single unified dependency file
└── DESIGN.md                 # Frontend design specification
```
