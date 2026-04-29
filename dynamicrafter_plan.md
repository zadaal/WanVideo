# Project: DynamiCrafter Local Video Generation Framework
## Prompt for IDE AI Assistant

---

## PROJECT OVERVIEW

Build a professional, locally-running AI video generation framework called **DynamiCrafter Studio**.
The user provides two images (start frame + end frame) and a text prompt, and the system generates
a short video that transitions from the first image to the second, guided by the prompt.

The framework is built around the open-source **DynamiCrafter** model by Doubiiu.
It runs on a **Windows PC with an NVIDIA GTX 1060 (6GB VRAM)**.

---

## TECH STACK

- **Backend**: Python 3.10+, FastAPI (not Flask), Uvicorn
- **ML Runtime**: PyTorch 2.x + CUDA 11.8, fp16 inference
- **Model**: DynamiCrafter 256x256 (lightest checkpoint, fits in 6GB VRAM)
- **Frontend**: Vanilla HTML + CSS + JavaScript (single-page app, no framework)
- **Communication**: REST API + Server-Sent Events (SSE) for real-time progress
- **Config**: YAML-based config file for all settings
- **CLI**: Optional command-line interface using argparse

---

## PROJECT STRUCTURE

```
dynamicrafter-studio/
│
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI app entry point
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes.py            # All API endpoints
│   │   └── schemas.py           # Pydantic request/response models
│   ├── core/
│   │   ├── __init__.py
│   │   ├── model_manager.py     # Model loading, VRAM management
│   │   ├── generator.py         # Video generation pipeline
│   │   ├── preprocessor.py      # Image preprocessing utilities
│   │   └── postprocessor.py     # Video saving, format conversion
│   └── utils/
│       ├── __init__.py
│       ├── logger.py            # Structured logging setup
│       └── job_queue.py         # Async job queue management
│
├── frontend/
│   ├── index.html               # Main UI (single file, self-contained)
│   ├── style.css                # Styles
│   └── app.js                   # Frontend logic
│
├── DynamiCrafter/               # Cloned repo (instructions below)
│   └── ...
│
├── checkpoints/
│   └── dynamicrafter_256_v1/
│       └── model.ckpt           # Downloaded manually (~3.7GB)
│
├── outputs/                     # Generated videos saved here
│
├── config/
│   └── default.yaml             # Default configuration
│
├── scripts/
│   ├── setup.bat                # Windows setup script
│   ├── start.bat                # Start the server
│   └── download_model.py        # Helper to download model weights
│
├── requirements.txt
├── .env.example
└── README.md
```

---

## MODULE SPECIFICATIONS

---

### 1. `config/default.yaml`

```yaml
server:
  host: "127.0.0.1"
  port: 8000
  reload: false

model:
  checkpoint_path: "checkpoints/dynamicrafter_256_v1/model.ckpt"
  config_path: "DynamiCrafter/configs/inference_256_v1.0.yaml"
  device: "cuda"          # "cuda" or "cpu"
  precision: "fp16"       # fp16 mandatory for 6GB VRAM
  cpu_offload: true       # Offload unused layers to RAM
  vae_slicing: true       # Reduce VRAM by slicing VAE decode

generation:
  width: 256
  height: 256
  num_frames: 16
  fps: 8
  default_steps: 30
  default_guidance_scale: 7.5
  max_steps: 50
  min_steps: 10

output:
  directory: "outputs"
  format: "mp4"
  keep_last_n: 50         # Auto-delete older outputs if > 50 files
```

---

### 2. `app/core/model_manager.py`

Responsibilities:
- Singleton model loader (load once, reuse)
- Load DynamiCrafter model with fp16 + CPU offload for 6GB VRAM
- Expose `model_state`: one of `unloaded`, `loading`, `ready`, `error`
- Expose `vram_used_gb` and `vram_total_gb` properties (via torch.cuda)
- Thread-safe: use asyncio.Lock to prevent concurrent load attempts
- On load error: set state to `error`, store error message, never crash the server

Key methods:
```python
async def load()          # Start loading in background
async def unload()        # Free VRAM
def is_ready() -> bool
def get_status() -> dict  # Returns state, vram info, gpu name
```

---

### 3. `app/core/preprocessor.py`

Responsibilities:
- Accept PIL Image or base64 string as input
- Resize to target resolution (default 256x256) with LANCZOS
- Normalize to [-1, 1] range
- Convert to fp16 torch tensor, shape: (1, 3, H, W)
- Handle RGBA → RGB conversion
- Validate image is not corrupt/empty before processing

---

### 4. `app/core/generator.py`

Responsibilities:
- Accept: start_tensor, end_tensor, prompt (str), steps (int), guidance_scale (float)
- Run DynamiCrafter inference pipeline
- Emit progress events via a callback: `on_progress(step: int, total: int, message: str)`
- Return: list of PIL Images (frames)
- Aggressively call `torch.cuda.empty_cache()` before and after generation
- Wrap entire inference in try/except, surface clean error messages

Key method:
```python
async def generate(
    start_frame: torch.Tensor,
    end_frame: torch.Tensor,
    prompt: str,
    steps: int,
    guidance_scale: float,
    progress_callback: Callable
) -> List[PIL.Image]
```

---

### 5. `app/core/postprocessor.py`

Responsibilities:
- Accept list of PIL Images + output path
- Write MP4 using OpenCV (cv2.VideoWriter) or imageio
- Set FPS from config
- Return final file path and file size
- Also provide a `frames_to_gif()` method for optional GIF export

---

### 6. `app/utils/job_queue.py`

Responsibilities:
- In-memory async job queue (no Redis/database needed)
- Job states: `queued`, `generating`, `done`, `error`
- Each job stores: id, status, progress (0–100), message, output_path, created_at
- Auto-cleanup jobs older than 24 hours
- Max 1 concurrent job (GPU constraint), queue the rest

Data structure per job:
```python
{
  "id": str,
  "status": "queued" | "generating" | "done" | "error",
  "progress": int,           # 0-100
  "message": str,            # Human-readable status
  "output_path": str | None,
  "error": str | None,
  "created_at": datetime,
  "updated_at": datetime
}
```

---

### 7. `app/api/schemas.py`

Pydantic models:

```python
class GenerateRequest(BaseModel):
    start_frame: str          # base64 encoded image
    end_frame: str            # base64 encoded image
    prompt: str
    steps: int = 30
    guidance_scale: float = 7.5
    negative_prompt: str = ""

class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    progress: int
    message: str
    output_path: Optional[str]
    error: Optional[str]

class SystemStatusResponse(BaseModel):
    model_state: str
    gpu_name: str
    vram_used_gb: float
    vram_total_gb: float
    cuda_available: bool
    active_jobs: int
    queued_jobs: int
```

---

### 8. `app/api/routes.py`

Endpoints:

```
GET  /api/health              → { status: "ok", version: "1.0" }

GET  /api/system/status       → SystemStatusResponse

POST /api/model/load          → { message: "loading" }
POST /api/model/unload        → { message: "unloaded" }

POST /api/generate            → { job_id: str }
GET  /api/job/{job_id}        → JobStatusResponse
GET  /api/job/{job_id}/stream → SSE stream of progress events
GET  /api/job/{job_id}/video  → FileResponse (MP4 download)

GET  /api/jobs                → List of recent jobs
DELETE /api/job/{job_id}      → Delete job and its output file
```

SSE format for `/api/job/{job_id}/stream`:
```
data: {"progress": 45, "message": "Running diffusion step 14/30"}
data: {"progress": 100, "message": "Done!", "output_ready": true}
```

---

### 9. `app/main.py`

- Create FastAPI app with CORS enabled for localhost
- Mount `frontend/` directory as static files at root `/`
- Mount `outputs/` directory at `/outputs`
- Include router from `api/routes.py`
- On startup: initialize model_manager (do NOT auto-load model)
- On shutdown: call model_manager.unload()
- Add request logging middleware

---

### 10. `frontend/index.html` + `frontend/app.js`

UI layout (single page, dark theme):

**Header**: App name + version

**Status Bar** (always visible at top):
- Server connection indicator (green/red dot)
- Model state indicator (unloaded / loading / ready)
- GPU info: name + VRAM used/total
- "Load Model" button → POST /api/model/load
- "Unload Model" button → POST /api/model/unload

**Frame Upload Area** (two side-by-side cards):
- Left card: "Start Frame" — drag & drop or click to upload
- Right card: "End Frame" — drag & drop or click to upload
- Each card shows a preview thumbnail once image is loaded
- Click preview to replace image

**Prompt Section**:
- Large textarea: "Describe the motion and transition..."
- Optional: "Negative prompt" collapsible field

**Settings Panel** (collapsible):
- Diffusion Steps slider (10–50, default 30)
- Guidance Scale slider (1–15, step 0.5, default 7.5)
- Output FPS display (read-only, from config)

**Generate Button**:
- Disabled until: model is ready AND both frames loaded AND prompt not empty
- Shows spinner while generating

**Progress Area** (appears during generation):
- Progress bar (0–100%)
- Status message text
- Estimated time remaining (simple calculation based on steps)
- Uses SSE connection to `/api/job/{job_id}/stream` for real-time updates

**Output Area** (appears when done):
- Video player (HTML5 `<video>` tag, autoplay loop muted)
- Download button → triggers browser download of MP4
- "Generate Again" button → resets UI keeping same frames/prompt
- Generation metadata: steps used, time taken, file size

**Job History** (collapsible panel at bottom):
- List of last 10 jobs with: timestamp, status, prompt preview
- Click any completed job to replay its video

---

### 11. `scripts/setup.bat`

Actions:
1. Check Python 3.10+ is installed
2. Create virtualenv `venv/`
3. Activate venv
4. Upgrade pip
5. Install PyTorch 2.x with CUDA 11.8:
   `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118`
6. Install requirements.txt
7. Clone DynamiCrafter if not present:
   `git clone https://github.com/Doubiiu/DynamiCrafter.git`
8. Create `outputs/` and `checkpoints/dynamicrafter_256_v1/` directories
9. Print instructions for manually downloading model.ckpt from HuggingFace

---

### 12. `requirements.txt`

```
fastapi>=0.110.0
uvicorn[standard]>=0.29.0
pydantic>=2.0.0
python-multipart
torch
torchvision
torchaudio
transformers>=4.33.1
accelerate
einops
omegaconf
pytorch-lightning==1.9.5
kornia
open-clip-torch
opencv-python
Pillow
numpy
scipy
tqdm
pyyaml
python-dotenv
aiofiles
```

---

## VRAM OPTIMIZATION NOTES (critical for GTX 1060)

These must be implemented in `model_manager.py` and `generator.py`:

1. Load model in fp16: `model = model.half()`
2. Enable CPU offload: keep only active layers on GPU, rest on RAM
3. Call `torch.cuda.empty_cache()` before loading and before/after each generation
4. Enable VAE slicing if available: `model.enable_vae_slicing()`
5. Do not pre-load model on server start — user must click "Load Model"
6. Unload model before system shutdown
7. If CUDA OOM occurs: catch `torch.cuda.OutOfMemoryError`, return clean error message
   "Not enough VRAM. Try reducing steps or restart the server."

---

## ERROR HANDLING

Every API endpoint must:
- Return proper HTTP status codes (400 for bad input, 500 for server errors)
- Return JSON error body: `{ "error": "human readable message", "detail": "..." }`
- Never expose raw Python tracebacks to the frontend
- Log full traceback server-side

---

## SETUP & RUN INSTRUCTIONS (to include in README.md)

```
1. Run scripts/setup.bat
2. Download model.ckpt from:
   https://huggingface.co/Doubiiu/DynamiCrafter_256/tree/main
   Place at: checkpoints/dynamicrafter_256_v1/model.ckpt
3. Run scripts/start.bat
4. Open browser: http://localhost:8000
5. Click "Load Model" and wait (~1-2 min)
6. Upload start frame, end frame, write prompt, generate!
```

---

## IMPLEMENTATION ORDER (recommended)

Build in this order so each step is testable:

1. Project structure + requirements.txt + config/default.yaml
2. app/utils/logger.py
3. app/core/preprocessor.py  ← test with a sample image
4. app/core/model_manager.py ← test model loading separately
5. app/core/generator.py
6. app/core/postprocessor.py
7. app/utils/job_queue.py
8. app/api/schemas.py
9. app/api/routes.py
10. app/main.py
11. frontend/ (index.html, style.css, app.js)
12. scripts/ (setup.bat, start.bat)
13. README.md

---

## NOTES FOR THE IDE AI

- Do not use Flask. Use FastAPI throughout.
- Do not use SQLite or any database. Job state is in-memory only.
- Do not use Redis or Celery. Use asyncio + threading for background tasks.
- The DynamiCrafter repo is cloned separately — do not reimplement the model.
  Import from it using sys.path.insert after the repo is cloned.
- All file paths should use pathlib.Path, not os.path strings.
- Use Python type hints everywhere.
- Each module should have a docstring explaining its purpose.
- Frontend must work without a build step — pure HTML/CSS/JS, no bundler.
- Target browser: Chrome (latest). No IE/Safari polyfills needed.
