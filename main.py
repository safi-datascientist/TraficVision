import os
import time
import socket
import ipaddress

# Start of the "time to ready" clock
_LAUNCH_START = time.perf_counter()

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from io import BytesIO
from threading import Lock
from urllib.parse import urlparse

import numpy as np
import httpx

from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, Request, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from starlette.datastructures import Headers
from pydantic import BaseModel, Field

try:
    import psutil  # optional: gives per-process memory (works on Windows too)
except ImportError:
    psutil = None

# The server runs the model with the small TensorFlow Lite runtime instead of
# full TensorFlow (TensorFlow alone needs most of a 500 MB container).
try:
    from ai_edge_litert.interpreter import Interpreter
    RUNTIME_NAME = "ai-edge-litert"
except ImportError:
    Interpreter = None
    RUNTIME_NAME = None


# ==========================================
# 0. TIME HELPERS
# ==========================================

IMPORTS_SECONDS = round(time.perf_counter() - _LAUNCH_START, 2)

print(
    f"[TIMING] Python imports took {IMPORTS_SECONDS} s",
    flush=True
)

APP_STARTED_AT = datetime.now(timezone.utc)


def elapsed_ms(start: float) -> float:
    """Milliseconds since `start` (a time.perf_counter() value)."""
    return round((time.perf_counter() - start) * 1000, 1)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def uptime_seconds() -> int:
    return int((datetime.now(timezone.utc) - APP_STARTED_AT).total_seconds())


# ==========================================
# 1. SETTINGS
# ==========================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


def env_flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes")


# Load the model when the server starts (so problems show up at deploy time,
# not on a user's first request). Set PRELOAD_MODEL=false to load lazily.
PRELOAD_MODEL = env_flag("PRELOAD_MODEL", "true")

# Run one dummy prediction right after loading, so the FIRST real request
# is not slower than the rest. Set WARMUP_ON_LOAD=false to skip it.
WARMUP_ON_LOAD = env_flag("WARMUP_ON_LOAD", "true")

# CPU threads used by the model. Raise locally for speed, e.g. in PowerShell:
#   $env:TFLITE_NUM_THREADS="4"
TFLITE_NUM_THREADS = int(os.getenv("TFLITE_NUM_THREADS", "2"))

# Keep this "false": the converted model already contains the ResNet50
# preprocessing inside it (the Lambda layer of your Keras model).
APPLY_PREPROCESS_INPUT = env_flag("APPLY_PREPROCESS_INPUT", "false")

# Reject very large uploads early (protects memory).
MAX_UPLOAD_MB = 10
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# Resize method. If accuracy looks off, try Image.Resampling.BILINEAR
# (the default in most Keras training pipelines).
RESIZE_METHOD = Image.Resampling.LANCZOS

# Transparent PNG areas are filled with this colour before prediction.
TRANSPARENT_BG_COLOR = (255, 255, 255)


# ==========================================
# 2. MODEL CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

# Created by convert_to_tflite.py
MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        BASE_DIR / "saved_models" / "1" / "resnet50_model.tflite"
    )
)

MODEL = None
MODEL_LOCK = Lock()

# How long the model took to load (seconds). None until it is loaded.
MODEL_LOAD_SECONDS = None

# Only one prediction runs at a time (a TFLite interpreter is not
# thread-safe, and it keeps memory predictable).
INFERENCE_LOCK = Lock()


# ==========================================
# 3. MEMORY DIAGNOSTICS
# ==========================================

def log_memory(stage):
    """
    Logs container memory (Linux cgroups, i.e. on the cloud) and
    process memory (RSS, if psutil is installed).
    """

    parts = []

    try:
        cgroup_paths = [
            (
                Path("/sys/fs/cgroup/memory.current"),
                Path("/sys/fs/cgroup/memory.max")
            ),
            (
                Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
                Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
            )
        ]

        for current_path, limit_path in cgroup_paths:

            if current_path.exists() and limit_path.exists():

                current = current_path.read_text().strip()
                limit = limit_path.read_text().strip()

                if limit == "max" or int(limit) > 2 ** 60:
                    limit_mb = "Unlimited"
                else:
                    limit_mb = f"{round(int(limit) / (1024 ** 2), 2)} MB"

                current_mb = round(int(current) / (1024 ** 2), 2)

                parts.append(
                    f"Container: {current_mb} MB / Limit: {limit_mb}"
                )

                break

    except Exception as e:

        parts.append(f"cgroup read error: {e}")

    if psutil is not None:

        try:
            rss_mb = psutil.Process().memory_info().rss / (1024 ** 2)
            parts.append(f"Process RSS: {rss_mb:.0f} MB")

        except Exception as e:
            parts.append(f"psutil error: {e}")

    if not parts:
        parts.append(
            "Memory information unavailable "
            "(not Linux cgroups, and psutil not installed)."
        )

    print(
        f"[MEMORY] {stage} | " + " | ".join(parts),
        flush=True
    )


# ==========================================
# 4. MODEL LOADING (TensorFlow Lite)
# ==========================================

def get_interpreter_class():
    """
    Uses the small ai-edge-litert runtime when installed (cloud).
    If it is missing (e.g. on your Windows PC), falls back to the TFLite
    interpreter that comes with TensorFlow, if TensorFlow is installed.
    """

    global Interpreter, RUNTIME_NAME

    if Interpreter is not None:
        return Interpreter

    try:
        import tensorflow as tf

    except ImportError:

        raise RuntimeError(
            "No TensorFlow Lite runtime found. "
            "Install it with: pip install ai-edge-litert"
        )

    Interpreter = tf.lite.Interpreter
    RUNTIME_NAME = "tensorflow.lite"

    return Interpreter


class TFLiteClassifier:
    """Small wrapper around a TFLite interpreter (batch of 1 image)."""

    def __init__(self, model_path: Path, num_threads: int):

        interpreter_class = get_interpreter_class()

        self.interpreter = interpreter_class(
            model_path=str(model_path),
            num_threads=num_threads
        )

        self.interpreter.allocate_tensors()

        input_detail = self.interpreter.get_input_details()[0]
        output_detail = self.interpreter.get_output_details()[0]

        self.input_index = input_detail["index"]
        self.output_index = output_detail["index"]
        self.input_dtype = input_detail["dtype"]

        input_shape = [int(v) for v in input_detail["shape"]]
        output_shape = [int(v) for v in output_detail["shape"]]

        self.input_shape = tuple(input_shape)          # (1, H, W, 3)
        self.output_shape = tuple(output_shape)        # (1, 43)
        self.height = input_shape[1]
        self.width = input_shape[2]
        self.num_classes = output_shape[-1]

    def predict(self, batch: np.ndarray) -> np.ndarray:
        """batch: float32 array shaped (1, H, W, 3). Returns (1, classes)."""

        self.interpreter.set_tensor(
            self.input_index,
            batch.astype(self.input_dtype, copy=False)
        )

        self.interpreter.invoke()

        return np.array(
            self.interpreter.get_tensor(self.output_index)
        )


def resnet_preprocess_numpy(batch: np.ndarray) -> np.ndarray:
    """
    Same as keras resnet50.preprocess_input (RGB -> BGR, minus ImageNet mean).
    Only used if APPLY_PREPROCESS_INPUT=true.
    """

    batch = batch[..., ::-1].astype(np.float32)

    batch -= np.array(
        [103.939, 116.779, 123.68],
        dtype=np.float32
    )

    return batch


def warm_up_model(model):
    """
    Runs one dummy prediction so the runtime does its one-time setup now
    instead of during the first real request.
    """

    try:

        warmup_start = time.perf_counter()

        dummy = np.zeros(
            (1, model.height, model.width, 3),
            dtype=np.float32
        )

        if APPLY_PREPROCESS_INPUT:
            dummy = resnet_preprocess_numpy(dummy)

        model.predict(dummy)

        print(
            f"[TIMING] Warm-up inference took {elapsed_ms(warmup_start)} ms",
            flush=True
        )

    except Exception as e:

        print(
            f"[MODEL] Warm-up skipped: {type(e).__name__}: {e}",
            flush=True
        )


def get_model():

    global MODEL, MODEL_LOAD_SECONDS

    if MODEL is None:

        with MODEL_LOCK:

            if MODEL is None:

                if not MODEL_PATH.exists():

                    raise RuntimeError(
                        f"Model file not found: {MODEL_PATH}. "
                        "Create it by running convert_to_tflite.py."
                    )

                print(
                    "[MODEL] Starting TFLite model loading...",
                    flush=True
                )

                print(
                    f"[MODEL] Model path: {MODEL_PATH}",
                    flush=True
                )

                print(
                    f"[MODEL] Model size: "
                    f"{round(MODEL_PATH.stat().st_size / (1024 ** 2), 2)} MB",
                    flush=True
                )

                log_memory("Before model loading")

                load_start = time.perf_counter()

                loaded_model = TFLiteClassifier(
                    MODEL_PATH,
                    TFLITE_NUM_THREADS
                )

                load_seconds = round(time.perf_counter() - load_start, 2)

                print(
                    "[MODEL] Model loaded successfully!",
                    flush=True
                )

                print(
                    f"[MODEL] Runtime: {RUNTIME_NAME} "
                    f"({TFLITE_NUM_THREADS} threads)",
                    flush=True
                )

                print(
                    f"[TIMING] Model load took {load_seconds} s",
                    flush=True
                )

                log_memory("After model loading")

                print(
                    "[MODEL] Input shape:",
                    loaded_model.input_shape,
                    flush=True
                )

                print(
                    "[MODEL] Output shape:",
                    loaded_model.output_shape,
                    flush=True
                )

                if loaded_model.num_classes != 43:

                    raise RuntimeError(
                        "Model must output exactly 43 classes."
                    )

                if WARMUP_ON_LOAD:
                    warm_up_model(loaded_model)
                    log_memory("After warm-up")

                # Only publish the model once every check has passed.
                MODEL = loaded_model
                MODEL_LOAD_SECONDS = load_seconds

    return MODEL


# ==========================================
# 5. APP LIFESPAN + FASTAPI APP
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    if PRELOAD_MODEL:

        try:
            get_model()

        except Exception as e:

            # Do not crash the app: /predict will retry loading
            # and report a clear error if it still fails.
            print(
                f"[STARTUP] Model preload failed: "
                f"{type(e).__name__}: {e}",
                flush=True
            )

    print(
        f"[STARTUP] Ready. Time since launch: "
        f"{time.perf_counter() - _LAUNCH_START:.2f} s "
        f"(imports {IMPORTS_SECONDS} s, "
        f"model load {MODEL_LOAD_SECONDS if MODEL_LOAD_SECONDS is not None else 'not loaded'} s)",
        flush=True
    )

    yield


app = FastAPI(
    title="Traffic Sign Recognition API",
    description="GTSRB 43-Class Traffic Sign Classification",
    version="1.0.0",
    lifespan=lifespan
)

origins = [
    "http://localhost",
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
    "https://traficvision-pctqjdjg4-acme-4a68.vercel.app",
    "https://traficvision-okj7ck8zn-acme-4a68.vercel.app",
    "https://traficvision-hzn85qcxy-acme-4a68.vercel.app"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    # lets the browser (your frontend) read the timing header
    expose_headers=["X-Process-Time-Ms"],
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Adds an X-Process-Time-Ms header (server time for the request)."""

    start = time.perf_counter()

    response = await call_next(request)

    response.headers["X-Process-Time-Ms"] = str(elapsed_ms(start))

    return response


# ==========================================
# 6. GROQ CLIENT
# ==========================================

llm = None
LLM_LOCK = Lock()


def get_llm():

    global llm

    if llm is None:

        with LLM_LOCK:

            if llm is None:

                if not GROQ_API_KEY:

                    raise RuntimeError(
                        "GROQ_API_KEY is not configured."
                    )

                # Imported here (not at the top) so the LangChain/Groq
                # packages do not use memory until they are needed.
                from langchain_groq import ChatGroq

                llm = ChatGroq(
                    model="openai/gpt-oss-20b",
                    temperature=0,
                    groq_api_key=GROQ_API_KEY
                )

    return llm


# ==========================================
# 7. TRAFFIC SIGN CLASSES
# ==========================================

CLASS_NAMES = {
    0: "Speed limit (20 km/h)",
    1: "Speed limit (30 km/h)",
    2: "Speed limit (50 km/h)",
    3: "Speed limit (60 km/h)",
    4: "Speed limit (70 km/h)",
    5: "Speed limit (80 km/h)",
    6: "End of speed limit (80 km/h)",
    7: "Speed limit (100 km/h)",
    8: "Speed limit (120 km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 metric tons",
    11: "Right-of-way at the next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 metric tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 metric tons"
}


# ==========================================
# 8. IMAGE PREPROCESSING
# ==========================================

def read_file_as_image(data: bytes, model):

    height = model.height
    width = model.width

    try:

        with Image.open(BytesIO(data)) as original_image:

            has_alpha = (
                original_image.mode in ("RGBA", "LA")
                or (
                    original_image.mode == "P"
                    and "transparency" in original_image.info
                )
            )

            if has_alpha:

                # Put transparent PNGs on a solid background instead of
                # letting the hidden pixels under the transparency (often
                # black) leak into the image.
                rgba = original_image.convert("RGBA")

                background = Image.new(
                    "RGBA",
                    rgba.size,
                    TRANSPARENT_BG_COLOR + (255,)
                )

                image = Image.alpha_composite(
                    background,
                    rgba
                ).convert("RGB")

            else:

                image = original_image.convert("RGB")

        image = image.resize(
            (width, height),
            RESIZE_METHOD
        )

        image_array = np.asarray(
            image,
            dtype=np.float32
        )

        return image_array

    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid image file. Please upload a valid image."
        )


# ==========================================
# 9. HEALTH CHECKS
# ==========================================

@app.get("/")
async def home():

    return {
        "message": "Traffic Sign Recognition API is running",
        "total_classes": len(CLASS_NAMES),
        "model_loaded": MODEL is not None,
        "model_load_seconds": MODEL_LOAD_SECONDS,
        "runtime": RUNTIME_NAME
    }


@app.get("/ping")
async def ping():

    return {
        "status": "success",
        "message": "Hello, I am alive!",
        "model_loaded": MODEL is not None,
        "model_load_seconds": MODEL_LOAD_SECONDS,
        "server_time_utc": utc_now_iso(),
        "started_at_utc": APP_STARTED_AT.isoformat(timespec="seconds"),
        "uptime_seconds": uptime_seconds()
    }


# ==========================================
# 10. PREDICTION ENDPOINT
# ==========================================

# NOTE: this is a normal `def` (not `async def`) on purpose.
# Model loading and inference are blocking, so FastAPI runs this in a
# worker thread and the server can still answer health checks meanwhile.

@app.post("/predict")
def predict(file: UploadFile = File(...)):

    allowed_types = [
        "image/jpeg",
        "image/png",
        "image/jpg",
        "image/webp"
    ]

    if file.content_type not in allowed_types:

        raise HTTPException(
            status_code=400,
            detail="Only JPG, PNG and WEBP images are supported."
        )

    request_start = time.perf_counter()

    # Milliseconds spent in each step, returned in the response too.
    timing = {}

    try:

        print(
            f"[PREDICT] Received file: {file.filename}",
            flush=True
        )

        step_start = time.perf_counter()

        image_data = file.file.read(MAX_UPLOAD_BYTES + 1)

        timing["read_upload"] = elapsed_ms(step_start)

        if not image_data:

            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        if len(image_data) > MAX_UPLOAD_BYTES:

            raise HTTPException(
                status_code=413,
                detail=f"Image is too large. Maximum size is {MAX_UPLOAD_MB} MB."
            )

        print(
            f"[PREDICT] Image size: "
            f"{len(image_data) / (1024 ** 2):.2f} MB",
            flush=True
        )

        # Close to 0 ms when the model is already loaded.
        step_start = time.perf_counter()

        model = get_model()

        timing["model_load"] = elapsed_ms(step_start)

        print(
            "[PREDICT] Preprocessing image...",
            flush=True
        )

        step_start = time.perf_counter()

        image = read_file_as_image(
            image_data,
            model
        )

        img_batch = np.expand_dims(
            image,
            axis=0
        )

        if APPLY_PREPROCESS_INPUT:

            img_batch = resnet_preprocess_numpy(img_batch)

        timing["preprocess"] = elapsed_ms(step_start)

        print(
            "[PREDICT] Running inference...",
            flush=True
        )

        log_memory("Before inference")

        # Includes any time spent waiting for another prediction to finish.
        step_start = time.perf_counter()

        with INFERENCE_LOCK:

            predictions = model.predict(img_batch)

        timing["inference"] = elapsed_ms(step_start)

        log_memory("After inference")

        predicted_class_id = int(
            np.argmax(predictions[0])
        )

        predicted_class = CLASS_NAMES[predicted_class_id]

        confidence = float(
            np.max(predictions[0])
        )

        timing["total"] = elapsed_ms(request_start)

        print(
            f"[PREDICT] Prediction completed: "
            f"{predicted_class} ({confidence * 100:.2f}%)",
            flush=True
        )

        print(
            f"[TIMING] /predict | " +
            " | ".join(f"{name}: {value} ms" for name, value in timing.items()),
            flush=True
        )

        return {
            "success": True,
            "class_id": predicted_class_id,
            "class": predicted_class,
            "confidence": confidence,
            "confidence_percentage": round(
                confidence * 100,
                2
            ),
            "timing_ms": timing,
            "timestamp_utc": utc_now_iso()
        }

    except HTTPException:

        raise

    except Exception as e:

        print(
            f"[PREDICT ERROR] {type(e).__name__}: {e}",
            flush=True
        )

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

    finally:

        file.file.close()


# ==========================================
# 11. PREDICT FROM IMAGE URL
# ==========================================
# Same model as /predict, but takes a link (a plain string), so tools that
# cannot upload files (such as an MCP connector) can use it.

class ImageURLRequest(BaseModel):

    image_url: str = Field(
        description="Direct public https link to a JPG, PNG or WEBP image"
    )


def check_public_url(url: str):
    """Blocks non-https links and addresses inside private networks."""

    try:

        parsed = urlparse(url)

        if parsed.scheme != "https" or not parsed.hostname:
            raise ValueError("Only https links are allowed.")

        addresses = socket.getaddrinfo(parsed.hostname, parsed.port or 443)

        for address in addresses:

            if not ipaddress.ip_address(address[4][0]).is_global:
                raise ValueError("Private network addresses are not allowed.")

    except (ValueError, OSError) as e:

        raise HTTPException(
            status_code=400,
            detail=f"Invalid image URL: {e}"
        )


MAX_REDIRECTS = 5


def download_image(url: str) -> bytes:

    data = bytearray()

    try:

        # Redirects are followed by hand, so every hop is checked
        # and a link cannot jump to a private address.
        with httpx.Client(timeout=15, follow_redirects=False) as client:

            for _ in range(MAX_REDIRECTS + 1):

                check_public_url(url)

                with client.stream("GET", url) as response:

                    if response.status_code in (301, 302, 303, 307, 308):

                        location = response.headers.get("location")

                        if location:
                            url = str(response.url.join(location))
                            continue

                    if response.status_code != 200:

                        raise HTTPException(
                            status_code=400,
                            detail=(
                                f"Could not download image: the link returned "
                                f"HTTP {response.status_code}."
                            )
                        )

                    for chunk in response.iter_bytes():

                        data.extend(chunk)

                        if len(data) > MAX_UPLOAD_BYTES:

                            raise HTTPException(
                                status_code=413,
                                detail=f"Image is too large. Maximum size is {MAX_UPLOAD_MB} MB."
                            )

                    return bytes(data)

            raise HTTPException(
                status_code=400,
                detail="Could not download image: too many redirects."
            )

    except (httpx.HTTPError, httpx.InvalidURL) as e:

        raise HTTPException(
            status_code=400,
            detail=f"Could not download image: {e}"
        )


# Normal `def`: downloading and inference are both blocking.
@app.post("/predict-url")
def predict_url(request: ImageURLRequest):
    """Predict a traffic sign from a public image link."""

    data = download_image(request.image_url)

    # Detect the type from the file itself (some hosts send a wrong header).
    try:

        with Image.open(BytesIO(data)) as image:
            content_type = Image.MIME.get(image.format, "")

    except (UnidentifiedImageError, Image.DecompressionBombError, OSError):

        raise HTTPException(
            status_code=400,
            detail="The link is not a valid image."
        )

    upload = UploadFile(
        file=BytesIO(data),
        filename="image_from_url",
        headers=Headers({"content-type": content_type})
    )

    # Reuse the same checks and model code as /predict.
    return predict(upload)


# ==========================================
# 12. DESCRIPTION ENDPOINT
# ==========================================

class DescriptionRequest(BaseModel):

    class_id: int = Field(ge=0, le=42)

    confidence: float = Field(ge=0, le=1)


# Normal `def` as well: the Groq call is a blocking network request.
@app.post("/description")
def generate_description(request: DescriptionRequest):

    request_start = time.perf_counter()

    try:

        predicted_class = CLASS_NAMES[request.class_id]

        confidence = request.confidence

        prompt = f"""
You are an expert traffic safety educator.

A traffic sign recognition model has predicted:

Traffic Sign: {predicted_class}

Confidence: {confidence:.4f}
Confidence Percentage: {round(confidence * 100, 2)}%

Explain this traffic sign using the following sections:

1. Meaning:
Explain what this traffic sign indicates.

2. Importance:
Explain why drivers should pay attention to this sign.

3. Recommended Action:
Explain what drivers should do when they see this sign.

4. Model Confidence:
Explain what the confidence percentage means.

Instructions:
- Use simple English.
- Keep the explanation clear and concise.
- Do not invent traffic laws.
- Do not claim the prediction is guaranteed to be correct.
- If confidence is below 70%, advise the user to verify
  the sign manually.
- Remind the driver to follow actual road signs and
  local traffic laws.
"""

        llm_start = time.perf_counter()

        description = get_llm().invoke(prompt).content

        llm_ms = elapsed_ms(llm_start)

        timing = {
            "llm": llm_ms,
            "total": elapsed_ms(request_start)
        }

        print(
            f"[TIMING] /description | llm: {timing['llm']} ms | "
            f"total: {timing['total']} ms",
            flush=True
        )

        return {
            "success": True,
            "class_id": request.class_id,
            "class": predicted_class,
            "confidence_percentage": round(
                confidence * 100,
                2
            ),
            "description": description,
            "timing_ms": timing,
            "timestamp_utc": utc_now_iso()
        }

    except Exception as e:

        print(
            f"[DESCRIPTION ERROR] {type(e).__name__}: {e}",
            flush=True
        )

        raise HTTPException(
            status_code=500,
            detail=f"Description generation failed: {str(e)}"
        )