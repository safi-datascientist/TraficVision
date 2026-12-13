# 🚦 TrafficVision – AI Traffic Sign Recognition

An AI-powered Traffic Sign Recognition System that uses deep learning to identify traffic signs from images and provides intelligent explanations using Generative AI.

TrafficVision combines a ResNet50 deep learning model with Groq AI to deliver traffic sign classification and AI-generated explanations through a modern web application.
# live demo:
     https://traficvision-hzn85qcxy-acme-4a68.vercel.app
## ✨ Features

- **43 Traffic Sign Classes:** Recognizes 43 categories of traffic signs from the German Traffic Sign Recognition Benchmark (GTSRB).
- **ResNet50 Deep Learning Model:** Uses a trained ResNet50 architecture for image classification.
- **AI-Powered Explanations:** Integrates Groq AI to generate human-readable explanations of recognized traffic signs.
- **Image Upload:** Upload traffic sign images in JPG, PNG, and WEBP formats.
- **Confidence Scores:** Displays prediction confidence alongside recognition results.
- **Lazy Model Loading:** Loads TensorFlow and the trained model only when a prediction is requested.
- **REST API:** Backend developed using FastAPI.
- **Responsive Interface:** Web-based interface for interacting with the recognition system.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| TensorFlow / Keras | Deep learning and model inference |
| ResNet50 | Traffic sign classification |
| NumPy | Numerical processing |
| Pillow (PIL) | Image processing |
| FastAPI | REST API development |
| Groq AI | AI-powered explanations |
| LangChain Groq | Groq model integration |
| Vercel | Frontend deployment |

## 🧠 AI Model

TrafficVision uses a trained ResNet50 model for traffic sign classification.

**Model details:**
- Architecture: ResNet50
- Dataset: German Traffic Sign Recognition Benchmark (GTSRB)
- Classification categories: 43
- Input: Traffic sign images
- Output: Predicted traffic sign class and confidence score

The trained model is stored at:

```text
saved_models/
└── 1/
    └── resnet50_model.keras
```

The model is loaded on demand rather than during application startup to reduce initial memory consumption.

## 📂 Project Structure

```text
TrafficVision/
│
├── main.py
│
├── saved_models/
│   └── 1/
│       └── resnet50_model.keras
│
├── requirements.txt
├── .env
├── .gitignore
│
└── README.md
```

*The frontend may be maintained in a separate project or directory.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd TrafficVision
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Replace the placeholder with your actual Groq API key.

Never publish your API key or commit your `.env` file to GitHub.

### 5. Run the Backend

Start the FastAPI development server:

```bash
fastapi dev main.py
```

Alternatively:

```bash
uvicorn main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

## 🔗 API Endpoints

| Endpoint | Purpose |
|---|---|
| `/` | API homepage and application status |
| `/ping` | Backend health check |
| `/predict` | Traffic sign image classification |
| `/description` | AI-powered traffic sign explanation |

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## 🔄 Application Workflow

1. User uploads a traffic sign image through the web interface.
2. The frontend sends the image to the FastAPI backend.
3. The backend loads TensorFlow and the trained ResNet50 model when the first prediction is requested.
4. The image is preprocessed for model inference.
5. The model predicts one of the 43 traffic sign categories.
6. The prediction and confidence score are returned to the frontend.
7. If requested, Groq AI generates an explanation of the recognized sign.

## 🚀 Deployment

**Frontend:** Deployed using Vercel.

**Backend:** Deployed using FastAPI Cloud.

For production deployment:

- Configure the `GROQ_API_KEY` environment variable in the backend deployment settings.
- Ensure the trained model is included in the deployment.
- Configure CORS to allow requests from the deployed frontend domain.
- Verify that the backend has sufficient memory for TensorFlow and ResNet50 inference.
- Test the health-check and prediction endpoints after deployment.

## 🔐 Environment Variables

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | API key for Groq AI integration |

## 📌 Future Improvements

- Real-time traffic sign recognition using a camera.
- Object detection for multiple traffic signs in a single image.
- Improved inference speed and model optimization.
- Support for additional traffic sign datasets.
- Multilingual AI-generated explanations.
- Mobile application integration.

## 👨‍💻 Project

**TrafficVision – AI Traffic Sign Recognition**

An intelligent application combining computer vision, deep learning, and generative AI to make traffic sign recognition more accessible and informative.

---

*Built with Python, TensorFlow, FastAPI, ResNet50, and Groq AI.*
