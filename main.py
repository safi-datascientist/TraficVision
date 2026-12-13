
import os

# Set these before importing TensorFlow
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from pathlib import Path
from io import BytesIO
from threading import Lock

import numpy as np
import tensorflow as tf

from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.applications.resnet50 import preprocess_input
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from pydantic import BaseModel, Field


# ==========================================
# 1. INITIALIZATION
# ==========================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

app = FastAPI(
    title="Traffic Sign Recognition API",
    description="GTSRB 43-Class Traffic Sign Classification",
    version="1.0.0"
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
)


# ==========================================
# 2. MODEL CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "saved_models" / "1" / "resnet50_model.keras"
)

MODEL = None
MODEL_LOCK = Lock()


def get_model():

    global MODEL

    if MODEL is None:

        with MODEL_LOCK:

            if MODEL is None:

                if not MODEL_PATH.exists():
                    raise RuntimeError(
                        f"Model file not found: {MODEL_PATH}"
                    )

                print("Loading TensorFlow model...")

                MODEL = tf.keras.models.load_model(
                    MODEL_PATH,
                    custom_objects={
                        "preprocess_input": preprocess_input
                    },
                    compile=False
                )

                print("Model loaded successfully!")
                print("Input shape:", MODEL.input_shape)
                print("Output shape:", MODEL.output_shape)

                if MODEL.output_shape[-1] != 43:
                    raise RuntimeError(
                        "Model must output exactly 43 classes."
                    )

    return MODEL


# ==========================================
# 3. GROQ CLIENT
# ==========================================

llm = None


def get_llm():

    global llm

    if llm is None:

        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not configured.")

        llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0,
            groq_api_key=GROQ_API_KEY
        )

    return llm


# ==========================================
# 4. TRAFFIC SIGN CLASSES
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
# 5. IMAGE PREPROCESSING
# ==========================================

def read_file_as_image(data: bytes):

    try:

        image = Image.open(BytesIO(data))
        image = image.convert("RGB")

        model = get_model()

        height = model.input_shape[1]
        width = model.input_shape[2]

        if height is None or width is None:
            raise ValueError("Model requires fixed image dimensions.")

        image = image.resize(
            (width, height),
            Image.Resampling.LANCZOS
        )

        image_array = np.array(
            image,
            dtype=np.float32
        )

        return image_array

    except (UnidentifiedImageError, OSError):

        raise HTTPException(
            status_code=400,
            detail="Invalid image file. Please upload a valid image."
        )


# ==========================================
# 6. HEALTH CHECK
# ==========================================

@app.get("/")
async def home():

    return {
        "message": "Traffic Sign Recognition API is running",
        "total_classes": len(CLASS_NAMES),
        "model_loaded": MODEL is not None
    }


@app.get("/ping")
async def ping():

    return {
        "status": "success",
        "message": "Hello, I am alive!"
    }


# ==========================================
# 7. PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/jpg",
        "image/webp"
    ]:

        raise HTTPException(
            status_code=400,
            detail="Only JPG, PNG and WEBP images are supported."
        )

    try:

        image_data = await file.read()

        if not image_data:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        model = get_model()

        image = read_file_as_image(image_data)

        img_batch = np.expand_dims(image, axis=0)

        predictions = model.predict(
            img_batch,
            verbose=0
        )

        predicted_class_id = int(
            np.argmax(predictions[0])
        )

        predicted_class = CLASS_NAMES[predicted_class_id]

        confidence = float(
            np.max(predictions[0])
        )

        return {
            "success": True,
            "class_id": predicted_class_id,
            "class": predicted_class,
            "confidence": confidence,
            "confidence_percentage": round(confidence * 100, 2)
        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

    finally:
        await file.close()


# ==========================================
# 8. DESCRIPTION ENDPOINT
# ==========================================

class DescriptionRequest(BaseModel):

    class_id: int = Field(ge=0, le=42)
    confidence: float = Field(ge=0, le=1)


@app.post("/description")
async def generate_description(request: DescriptionRequest):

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

        description = get_llm().invoke(prompt).content

        return {
            "success": True,
            "class_id": request.class_id,
            "class": predicted_class,
            "confidence_percentage": round(confidence * 100, 2),
            "description": description
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Description generation failed: {str(e)}"
        )
