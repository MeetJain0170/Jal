"""
config.py — Central configuration for JalDrishti Maritime Security Vision System.
All modules import from here. Supports environment variables (and optional .env)
so local dev, Docker, Hugging Face Spaces, Render, and Railway work without
editing code.
"""
import os
import sys
import torch

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    try:
        return int(val)
    except ValueError:
        return default


BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(BACKEND_DIR)
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
ML_DIR = os.path.join(BASE_DIR, "ml")
WEIGHTS_DIR = os.path.join(BASE_DIR, "data", "weights")
for _sys_p in (BACKEND_DIR, ML_DIR, BASE_DIR):
    if _sys_p not in sys.path:
        sys.path.insert(0, _sys_p)

if not os.environ.get("HF_HOME"):
    os.environ["HF_HOME"] = os.path.join(BASE_DIR, ".cache", "huggingface")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
# Skip Hugging Face Hub HEAD network round-trips when DFN2B-CLIP + BioCLIP are already cached locally
_hf_hub = os.path.join(os.environ["HF_HOME"], "hub")
if (
    not os.environ.get("HF_HUB_OFFLINE")
    and os.path.isdir(os.path.join(_hf_hub, "models--apple--DFN2B-CLIP-ViT-B-16"))
    and os.path.isdir(os.path.join(_hf_hub, "models--imageomics--bioclip"))
):
    os.environ["HF_HUB_OFFLINE"] = "1"

# ── Runtime / Server configuration ───────────────────────────────────────────
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = _env_int("PORT", 5500)

# Deployment resource profile:
#   "cloud"    -> Free/low-RAM cloud (Render/Railway/Fly): lazy load, YOLOE-11s, BioCLIP off, <=10s/720p video
#   "lite"     -> Low-RAM server: single YOLO + 640px + 960px max enhance
#   "balanced" -> Mid-tier server: marine + diver YOLO @ 960px
#   "full"     -> Local GPU / high-RAM workstation: full multi-model ensemble @ 1280px
RUNTIME_PROFILE = os.environ.get("JALDRISHTI_PROFILE", "balanced").strip().lower()
if RUNTIME_PROFILE not in {"cloud", "lite", "balanced", "full"}:
    RUNTIME_PROFILE = "balanced"

_IS_LOW_MEM = RUNTIME_PROFILE in {"cloud", "lite"}
LAZY_LOAD_MODELS = _env_bool("LAZY_LOAD_MODELS", RUNTIME_PROFILE == "cloud")

MAX_ENHANCE_SIDE = _env_int(
    "MAX_ENHANCE_SIDE",
    960 if _IS_LOW_MEM else 1280,
)
# Depth estimation (set false to force ultra-fast heuristic depth on low-RAM hosts)
ENABLE_MIDAS = _env_bool("ENABLE_MIDAS", True)
# v8 Depth backend: "auto" (prefers Depth Anything V2 if cached/installed, else tiled MiDaS_small),
# "depth_anything_v2", or "midas"
DEPTH_BACKEND = os.environ.get("DEPTH_BACKEND", "auto").strip().lower()
DEPTH_ANYTHING_MODEL_ID = os.environ.get(
    "DEPTH_ANYTHING_MODEL_ID", "depth-anything/Depth-Anything-V2-Small-hf"
).strip()

# v8/v9 Enhancement, Graph-CRAG, Multi-Agent, Boundless OOD & Latency SLA flags
ENABLE_PHYSICS_ENHANCE = _env_bool("ENABLE_PHYSICS_ENHANCE", True)
ENABLE_WAVELET_VIDEO = _env_bool("ENABLE_WAVELET_VIDEO", True)
ENABLE_GRAPH_RAG = _env_bool("ENABLE_GRAPH_RAG", True)
ENABLE_VISION_AGENT = _env_bool("ENABLE_VISION_AGENT", True)
N8N_HITL_THRESHOLD = float(os.environ.get("N8N_HITL_THRESHOLD", "70.0"))

# v9 Hard Latency SLAs & Boundless Open-World RAG Discovery
ENHANCE_SLA_SEC = float(os.environ.get("ENHANCE_SLA_SEC", "1.0"))
DETECT_BUDGET_SEC = float(os.environ.get("DETECT_BUDGET_SEC", "8.5"))
CAMERA_HFOV_DEG = float(os.environ.get("CAMERA_HFOV_DEG", "72.0"))
ENABLE_OOD_RAG_DISCOVERY = _env_bool("ENABLE_OOD_RAG_DISCOVERY", True)
ENABLE_WORMS_LOOKUP = _env_bool("ENABLE_WORMS_LOOKUP", True)
WORMS_TIMEOUT_SEC = float(os.environ.get("WORMS_TIMEOUT_SEC", "1.2"))
OOD_MARGIN_THRESH = float(os.environ.get("OOD_MARGIN_THRESH", "0.065"))

def _resolve_weight(filename: str) -> str:
    in_weights = os.path.join(WEIGHTS_DIR, filename)
    if os.path.isfile(in_weights):
        return in_weights
    return filename


# Segmentation, Open-Vocab YOLOE, Specialist Species Classifier & Agentic/n8n
ENABLE_YOLOE_SEGMENTER = _env_bool("ENABLE_YOLOE_SEGMENTER", True)
YOLOE_WEIGHTS = os.environ.get(
    "YOLOE_WEIGHTS",
    _resolve_weight("yoloe-11s-seg.pt" if _IS_LOW_MEM else "yoloe-11m-seg.pt"),
)
YOLOE_CONF_THRESH = float(os.environ.get("YOLOE_CONF_THRESH", "0.18"))
YOLOE_IMG_SIZE = _env_int("YOLOE_IMG_SIZE", 640)

# Prompt-Free YOLOE safety net (4,585 built-in classes — catches close-ups like Sea Lion)
ENABLE_YOLOE_PROMPT_FREE = _env_bool("ENABLE_YOLOE_PROMPT_FREE", RUNTIME_PROFILE != "cloud")
YOLOE_PF_WEIGHTS = os.environ.get("YOLOE_PF_WEIGHTS", _resolve_weight("yoloe-11s-seg-pf.pt"))
YOLOE_PF_CONF_THRESH = float(os.environ.get("YOLOE_PF_CONF_THRESH", "0.16"))

# Stage 2 Specialist Crop Classifier: DFN2B-CLIP (Domain & Distractor Gate) + BioCLIP (Species ID)
ENABLE_SPECIES_CLASSIFIER = _env_bool("ENABLE_SPECIES_CLASSIFIER", RUNTIME_PROFILE != "cloud")
SIGLIP2_MODEL_ID = os.environ.get("SIGLIP2_MODEL_ID", "hf-hub:apple/DFN2B-CLIP-ViT-B-16")
BIOCLIP_MODEL_ID = os.environ.get("BIOCLIP_MODEL_ID", "hf-hub:imageomics/bioclip")
ENABLE_BIOCLIP = _env_bool("ENABLE_BIOCLIP", not _IS_LOW_MEM)

# Optional MBARI FathomNet/megalodon-2024-yolov11 universal marine proposer
# Heavy YOLO11x (~56M params): auto-enables on CUDA GPU or "full" profile; off on CPU balanced/cloud for fast latency.
ENABLE_FATHOMNET_PROPOSER = os.environ.get(
    "ENABLE_FATHOMNET_PROPOSER",
    "auto" if (torch.cuda.is_available() or RUNTIME_PROFILE == "full") else "false",
).strip().lower()
FATHOMNET_REPO_ID = os.environ.get("FATHOMNET_REPO_ID", "FathomNet/megalodon-2024-yolov11")
FATHOMNET_WEIGHTS_FILE = os.environ.get("FATHOMNET_WEIGHTS_FILE", "mbari-megalodon-yolo11x.pt")
FATHOMNET_WEIGHTS_PATH = os.environ.get("FATHOMNET_WEIGHTS_PATH", "").strip()

# Optional fine-tuned YOLO11-Seg / CLIP Probe checkpoints defined after CHECKPOINT_DIR below

ENABLE_SAM_SEGMENTATION = _env_bool("ENABLE_SAM_SEGMENTATION", not _IS_LOW_MEM)
FASTSAM_WEIGHTS = os.environ.get("FASTSAM_WEIGHTS", "FastSAM-s.pt")
N8N_WEBHOOK_URL = os.environ.get("N8N_WEBHOOK_URL", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
ENABLE_GEMINI_SEGMENTATION = _env_bool("ENABLE_GEMINI_SEGMENTATION", False)

# ── Data paths ───────────────────────────────────────────────────────────────
DATA_DIR     = os.path.join(BASE_DIR, 'data')
RAW_DIR      = os.path.join(DATA_DIR, 'raw')
ENHANCED_DIR = os.path.join(DATA_DIR, 'enhanced')
SAMPLE_DIR   = os.path.join(DATA_DIR, 'sample')

# ── Output paths ─────────────────────────────────────────────────────────────
OUTPUT_DIR     = os.path.join(BASE_DIR, 'outputs')
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, 'checkpoints')
RESULTS_DIR    = os.path.join(OUTPUT_DIR, 'results')
LOGS_DIR       = os.path.join(OUTPUT_DIR, 'logs')
GALLERY_DIR    = os.path.join(OUTPUT_DIR, 'gallery')
GALLERY_JSON   = os.path.join(GALLERY_DIR, 'gallery.json')

for _d in [OUTPUT_DIR, CHECKPOINT_DIR, RESULTS_DIR, LOGS_DIR, GALLERY_DIR]:
    os.makedirs(_d, exist_ok=True)

CUSTOM_UNDERWATER_YOLO = os.environ.get(
    "CUSTOM_UNDERWATER_YOLO", os.path.join(CHECKPOINT_DIR, "underwater_yolo.pt")
)
UNDERWATER_YOLO_URL = os.environ.get(
    "UNDERWATER_YOLO_URL",
    "https://huggingface.co/Meet-Jain-0170/JalDrishti/resolve/main/checkpoints/underwater_yolo.pt",
).strip()
CLIP_PROBE_PATH = os.environ.get(
    "CLIP_PROBE_PATH", os.path.join(CHECKPOINT_DIR, "clip_probe.pt")
)
CLIP_PROBE_URL = os.environ.get(
    "CLIP_PROBE_URL",
    "https://huggingface.co/Meet-Jain-0170/JalDrishti/resolve/main/checkpoints/clip_probe.pt",
).strip()

# ── Model architecture ───────────────────────────────────────────────────────
IMAGE_HEIGHT       = 256
IMAGE_WIDTH        = 256
IMAGE_CHANNELS     = 3
UNET_BASE_FEATURES = 64
UNET_INIT_FEATURES = UNET_BASE_FEATURES   # alias kept for train.py

# ── Patch inference ───────────────────────────────────────────────────────────
PATCH_SIZE    = 256
PATCH_OVERLAP = 64
BLEND_ALPHA   = 0.65   # weight for model output; 1.0=pure model, 0.0=pure original
                        # 0.65 = natural restoration balance; 0.85 was causing over-darkening

# ── Training hyper-parameters ────────────────────────────────────────────────
BATCH_SIZE     = 8
LEARNING_RATE  = 1e-4
NUM_EPOCHS     = 80
TRAIN_SPLIT    = 0.8
RANDOM_SEED    = 42
GRAD_CLIP_NORM = 1.0

# ── Loss weights ──────────────────────────────────────────────────────────────
# Loss weights — tuned for NATURAL color fidelity over cinematic contrast
# Old sum: 1.35 (over-biased to edge/structure). New sum: ~1.0 (balanced).
LOSS_W_L1      = 0.40   # Pixel-level fidelity (primary anchor)
LOSS_W_SSIM    = 0.25   # Structural similarity (perceptual quality)
LOSS_W_PERC    = 0.12   # Perceptual VGG features (reduced to avoid over-sharpening)
LOSS_W_EDGE    = 0.08   # Edge preservation (reduced — was pushing cinematic look)
LOSS_W_TV      = 0.08   # Total Variation — smoothness, prevent static hallucination
LOSS_W_PHYSICS = 0.12   # Dark channel prior — prevents magenta bleeds
LOSS_W_CHROMA  = 0.08   # NEW: LAB chroma (A+B) preservation — prevents color drain/monochrome look

LOSS_SCALE_FULL    = 1.0
LOSS_SCALE_HALF    = 0.4
LOSS_SCALE_QUARTER = 0.2

# ── LR Scheduler ─────────────────────────────────────────────────────────────
USE_LR_SCHEDULER = True
LR_MIN           = 1e-6

# ── Early stopping ────────────────────────────────────────────────────────────
EARLY_STOP_PATIENCE = 10
EARLY_STOP_METRIC   = "psnr"
SAVE_FREQ           = 10

# ── Hardware ─────────────────────────────────────────────────────────────────
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_WORKERS = 0
PIN_MEMORY  = torch.cuda.is_available()

# ── Evaluation & visualisation ───────────────────────────────────────────────
NUM_VISUALIZATION_SAMPLES = 5
SAVE_ALL_PREDICTIONS      = False

# ── Detection (max-quality profile) ──────────────────────────────────────────
# High-capacity model + larger inference size + TTA/multi-scale.
def _pick_trained_yolo_weights() -> str:
    """
    Prefer Step 7 training outputs when available (best > last), else fallback.

    We check a few common locations because training/output cwd can vary and
    users may copy weights in manually.
    """
    candidates = [
        # Expected Ultralytics output from Step 7
        os.path.join(BASE_DIR, "runs", "marine", "v1", "weights", "best.pt"),
        os.path.join(BASE_DIR, "runs", "marine", "v1", "weights", "last.pt"),
        # Local downloaded artifacts (e.g. from Hugging Face dataset mirror)
        os.path.join(BASE_DIR, "data", "JalDrishti", "best.pt"),
        # If user copied only the file into runs/
        os.path.join(BASE_DIR, "runs", "best.pt"),
        os.path.join(BASE_DIR, "runs", "last.pt"),
        # Fallback
        "yolov8l-worldv2.pt",
    ]
    for p in candidates:
        if p.endswith(".pt") and os.path.isabs(p) and os.path.exists(p):
            return p
        if not os.path.isabs(p):
            return p  # fallback model name
    return "yolov8l-worldv2.pt"


YOLO_WEIGHTS = os.environ.get("YOLO_WEIGHTS", "").strip() or _pick_trained_yolo_weights()
_USING_TRAINED_WEIGHTS = isinstance(YOLO_WEIGHTS, str) and (os.path.isabs(YOLO_WEIGHTS) and os.path.exists(YOLO_WEIGHTS))
# Early epochs produce low-confidence boxes; use a softer threshold while training checkpoints are used.
YOLO_CONF_THRESH = 0.08 if _USING_TRAINED_WEIGHTS else 0.12
YOLO_IOU_THRESH  = 0.45
YOLO_IMG_SIZE    = _env_int(
    "YOLO_IMG_SIZE",
    640 if _IS_LOW_MEM else 1280,
)
YOLO_TTA         = False
YOLO_MULTI_SCALE = False

# ── Diver detection (pretrained, COCO person → Diver) ─────────────────────────
# Your custom-trained marine model does not include a "diver" class. To keep
# diver detection, we run a pretrained model alongside the marine model and merge.
ENABLE_DIVER_DETECTOR = _env_bool("ENABLE_DIVER_DETECTOR", not _IS_LOW_MEM)
DIVER_WEIGHTS         = os.environ.get(
    "DIVER_WEIGHTS",
    "yolov8n.pt" if _IS_LOW_MEM else ("yolov8x.pt" if os.path.exists(os.path.join(BASE_DIR, "yolov8x.pt")) else "yolov8s.pt"),
)
DIVER_CONF_THRESH     = 0.18
DIVER_IOU_THRESH      = 0.45
DIVER_IMG_SIZE        = _env_int("DIVER_IMG_SIZE", YOLO_IMG_SIZE)

# ── Specialist detectors (optional, togglable) ───────────────────────────────
# These run alongside the marine + diver detectors when enabled and keep only
# their target classes for stronger class-specific recall.
ENABLE_SHARK_DETECTOR  = _env_bool("ENABLE_SHARK_DETECTOR", RUNTIME_PROFILE == "full")
SHARK_WEIGHTS          = os.environ.get("SHARK_WEIGHTS", "yolov8l.pt")
SHARK_CONF_THRESH      = 0.15
SHARK_IOU_THRESH       = 0.45
SHARK_IMG_SIZE         = _env_int("SHARK_IMG_SIZE", YOLO_IMG_SIZE)

ENABLE_FISH_DETECTOR   = _env_bool("ENABLE_FISH_DETECTOR", RUNTIME_PROFILE == "full")
FISH_WEIGHTS           = os.environ.get("FISH_WEIGHTS", "yolov8m.pt")
FISH_CONF_THRESH       = 0.15
FISH_IOU_THRESH        = 0.45
FISH_IMG_SIZE          = _env_int("FISH_IMG_SIZE", YOLO_IMG_SIZE)

# Hard minimum confidence filter applied before final response.
DETECTION_MIN_CONFIDENCE = 0.12
STRICT_MARINE_LABELS_ONLY = _env_bool("STRICT_MARINE_LABELS_ONLY", False)
ENABLE_WORLD_MARINE_AUGMENT = _env_bool("ENABLE_WORLD_MARINE_AUGMENT", not _IS_LOW_MEM)
ENABLE_STRUCTURE_RESCUE = False
# Runtime behavior mode for /api/detect:
# - marine_clean: strict diver/fish/shark outputs, low noise
# - full_debug:   keep wider labels/augmentations for debugging
DETECTION_MODE = os.environ.get("DETECTION_MODE", "marine_clean")

# Active detector profile for /api/detect when request does not provide one.
# Allowed: "base", "marine_only", "shark_focus", "fish_focus", "full"
DETECTION_PROFILE      = os.environ.get(
    "DETECTION_PROFILE",
    "full" if RUNTIME_PROFILE == "full" else "base",
)

# ── Detection input preprocessing ─────────────────────────────────────────────
# If True, `/api/detect` will run inference on the "classical OpenCV polish"
# image (same resolution) instead of the raw uploaded image.
DETECT_ON_OPENCV_POLISH = False

# ── Depth estimation ─────────────────────────────────────────────────────────
MIDAS_MODEL_TYPE = "MiDaS_small"

# ── Water quality ────────────────────────────────────────────────────────────
TURBIDITY_DARK_PATCH_PCT = 0.001

# ── Video processing (v7 Temporal Enhancement + BoT-SORT GMC + Bi-RNN) ───────
VIDEO_MAX_FRAMES  = _env_int("VIDEO_MAX_FRAMES", 240 if RUNTIME_PROFILE == "cloud" else 360)
VIDEO_FPS_DEFAULT = 24
VIDEO_MAX_SIDE    = _env_int("VIDEO_MAX_SIDE", 720 if RUNTIME_PROFILE != "full" else 960)
VIDEO_DETECT_IMGSZ = _env_int("VIDEO_DETECT_IMGSZ", 480 if RUNTIME_PROFILE != "full" else 640)
VIDEO_DEFAULT_STRIDE = _env_int(
    "VIDEO_DEFAULT_STRIDE",
    1 if torch.cuda.is_available() else (3 if _IS_LOW_MEM else 2),
)
ENABLE_VIDEO_OPTICAL_FLOW = _env_bool("ENABLE_VIDEO_OPTICAL_FLOW", True)
VIDEO_OUTPUT_DIR  = os.path.join(OUTPUT_DIR, 'videos')
os.makedirs(VIDEO_OUTPUT_DIR, exist_ok=True)

# ── Data pipeline ────────────────────────────────────────────────────────────
DATASET_TYPE      = 'paired'
USE_AUGMENTATION  = False
AUGMENTATION_PROB = 0.5

# ── Logging ───────────────────────────────────────────────────────────────────
PRINT_FREQ = 10
VERBOSE    = True