# 🚦 TrafficVision – AI Traffic Sign Recognition

TrafficVision is an AI-powered traffic sign recognition system that classifies traffic signs from uploaded images and provides human-readable explanations using Generative AI.

It combines a trained **ResNet50** image-classification model with **Groq AI**, exposing the functionality through a **FastAPI** backend and a modern web interface.

<p align="center">
  <a href="https://traficvision-hzn85qcxy-acme-4a68.vercel.app"><strong>🚀 Live Application</strong></a>
</p>

---

## 📑 Table of Contents

- [Live Application](#live-application)
- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [AI Model](#ai-model)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [API Reference](#api-reference)
- [Application Workflow](#application-workflow)
- [Deployment](#deployment)
- [Environment Variables](#environment-variables)
- [Future Improvements](#future-improvements)
- [Project Information](#project-information)

---

<a id="live-application"></a>
## 🚀 Live Application

Try TrafficVision:

**[Open TrafficVision](https://traficvision-hzn85qcxy-acme-4a68.vercel.app)**

---

<a id="overview"></a>
## 🧭 Overview

TrafficVision uses deep learning to recognize traffic signs in images. After a sign is classified, the application can use Groq AI to generate an accessible explanation of the predicted sign.

The system is built around three main components:

1. **Computer Vision:** A trained ResNet50 model classifies traffic sign images.
2. **Backend API:** FastAPI handles image requests, model inference, and explanation requests.
3. **Generative AI:** Groq AI generates human-readable information about the recognized sign.

---

<a id="features"></a>
## ✨ Features

- **43 Traffic Sign Classes:** Recognizes 43 traffic sign categories from the German Traffic Sign Recognition Benchmark (GTSRB).
- **ResNet50 Classification:** Uses a trained ResNet50 architecture for image-based traffic sign recognition.
- **AI-Powered Explanations:** Integrates Groq AI to explain recognized traffic signs in natural language.
- **Image Upload:** Supports JPG, PNG, and WEBP image formats.
- **Confidence Scores:** Returns a confidence score with the predicted class.
- **Lazy Model Loading:** Loads TensorFlow and the trained model when a prediction is requested rather than during initial application startup.
- **REST API:** Provides backend functionality through FastAPI endpoints.
- **Web Interface:** Offers a responsive interface for submitting images and viewing recognition results.

---

<a id="tech-stack"></a>
## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| TensorFlow / Keras | Deep learning and model inference |
| ResNet50 | Traffic sign image classification |
| NumPy | Numerical processing |
| Pillow (PIL) | Image processing |
| FastAPI | REST API development |
| Groq AI | AI-generated traffic sign explanations |
| LangChain Groq | Groq model integration |
| Vercel | Frontend deployment |
| FastAPI Cloud | Backend deployment |

---

<a id="ai-model"></a>
## 🧠 AI Model

TrafficVision uses a trained **ResNet50** model to classify traffic sign images into one of 43 categories.

### Model Details

| Property | Details |
|---|---|
| Architecture | ResNet50 |
| Dataset | German Traffic Sign Recognition Benchmark (GTSRB) |
| Number of classes | 43 |
| Input | Traffic sign image |
| Output | Predicted traffic sign class and confidence score |

### Model Location

The trained model is stored in the following directory:

```text
saved_models/
└── 1/
    └── resnet50_model.keras
```

The model is loaded on demand when the first prediction is requested. This lazy-loading approach helps reduce the application's initial startup and memory overhead.

---

<a id="project-structure"></a>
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
└── README.md
```

> The frontend may be maintained in a separate project or directory, depending on the deployment setup.

---

<a id="installation-and-setup"></a>
## ⚙️ Installation and Setup

Follow these steps to run the TrafficVision backend locally.

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd TrafficVision
```

Replace `YOUR_REPOSITORY_URL` with the actual Git repository URL.

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```bat
venv\Scripts\activate.bat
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

Replace the placeholder with your own Groq API key.

**Security note:** Never publish your API key or commit your `.env` file to GitHub. Make sure `.env` is included in `.gitignore`.

### 5. Run the Backend

Start the FastAPI development server:

```bash
fastapi dev main.py
```

Alternatively, use Uvicorn:

```bash
uvicorn main:app --reload
```

The backend will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

---

<a id="api-reference"></a>
## 🔗 API Reference

TrafficVision exposes the following FastAPI endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /` | API homepage and application status |
| `GET /ping` | Backend health check |
| `POST /predict` | Classifies an uploaded traffic sign image |
| `POST /description` | Generates an AI-powered explanation |

### Interactive Documentation

When the backend is running locally, open:

**[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)**

Use the Swagger UI to inspect endpoint schemas and test API requests.

> The exact request fields and response structure depend on the implementation in `main.py`. Refer to the interactive API documentation for the authoritative schema.

---

<a id="application-workflow"></a>
## 🔄 Application Workflow

1. The user uploads a traffic sign image through the web interface.
2. The frontend sends the image to the FastAPI backend.
3. The backend loads TensorFlow and the trained ResNet50 model when a prediction is first requested.
4. The uploaded image is processed into the format expected by the model.
5. ResNet50 predicts one of the 43 traffic sign categories.
6. The backend returns the predicted class and confidence score.
7. When an explanation is requested, the backend uses Groq AI to generate a human-readable description.
8. The frontend displays the recognition result and explanation.

---

<a id="deployment"></a>
## 🚀 Deployment

TrafficVision uses separate frontend and backend deployments.

| Component | Platform |
|---|---|
| Frontend | Vercel |
| Backend API | FastAPI Cloud |

### Production Checklist

Before deploying or updating the application:

- Configure `GROQ_API_KEY` in the backend deployment environment.
- Include the trained model file in the backend deployment.
- Configure CORS to allow requests from the deployed frontend domain.
- Confirm that the backend has sufficient memory for TensorFlow and ResNet50 inference.
- Verify the health-check endpoint.
- Test image uploads and prediction responses.
- Test the AI explanation endpoint.
- Confirm that the frontend is configured to use the correct backend API URL.

---

<a id="environment-variables"></a>
## 🔐 Environment Variables

| Variable | Description | Required |
|---|---|---|
| `GROQ_API_KEY` | API key used for Groq AI integration | For AI explanations |

Keep credentials in environment variables rather than hardcoding them in source files.

---

<a id="future-improvements"></a>
## 📌 Future Improvements

Potential areas for extending TrafficVision include:

- Real-time traffic sign recognition through a camera.
- Object detection for identifying multiple traffic signs in one image.
- Faster inference through model optimization.
- Support for additional traffic sign datasets.
- Multilingual AI-generated explanations.
- Mobile application integration.

---

<a id="project-information"></a>
## 👨‍💻 Project Information

**TrafficVision – AI Traffic Sign Recognition**

An intelligent application that combines computer vision, deep learning, and generative AI to make traffic sign recognition more accessible and informative.

---

*Built with Python, TensorFlow, FastAPI, ResNet50, and Groq AI.*
