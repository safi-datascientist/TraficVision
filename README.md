 <div align="center">

# 🚦 TrafficVision – AI Traffic Sign Recognition

### Recognize the sign. Understand the road.

**An AI-powered traffic sign recognition platform combining ResNet50 deep learning with Generative AI explanations.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Visit%20App-3B82F6?style=for-the-badge&logo=vercel&logoColor=white)](https://traficvision-hzn85qcxy-acme-4a68.vercel.app)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ResNet50](https://img.shields.io/badge/Model-ResNet50-8A2BE2?style=for-the-badge)](https://keras.io/api/applications/resnet/)
[![Groq](https://img.shields.io/badge/Groq-GPT--OSS-7C4DFF?style=for-the-badge)](https://groq.com/)

[**Live Application**](https://traficvision-hzn85qcxy-acme-4a68.vercel.app) · [Features](#-features) · [Architecture](#-architecture) · [Tech Stack](#-tech-stack) · [Model Details](#-model-details) · [Quick Start](#-quick-start) · [API Reference](#-api-reference) · [Roadmap](#-roadmap)

</div>

---

## 🚦 Overview

**TrafficVision** is an AI-powered traffic sign recognition system that identifies traffic signs from uploaded images and generates intelligent explanations of the recognized signs.

Powered by a trained **ResNet50 deep learning model**, the system classifies images into **43 traffic sign categories** from the German Traffic Sign Recognition Benchmark (GTSRB).

TrafficVision also integrates **Groq AI** to transform model predictions into human-readable explanations, making traffic sign recognition more informative and accessible.

Unlike a traditional image classifier that simply returns a class label, TrafficVision combines computer vision and Generative AI to provide both recognition results and contextual explanations.

> 🔗 **Try it now:** [Open TrafficVision](https://traficvision-hzn85qcxy-acme-4a68.vercel.app)

---

## ✨ Features

| | Feature | Description |
|---|---|---|
| 🧠 | **Deep Learning Classification** | ResNet50-based image classification using TensorFlow/Keras. |
| 🚦 | **43 Traffic Sign Classes** | Recognizes 43 different traffic sign categories from GTSRB. |
| 📊 | **Confidence Scores** | Displays the model's confidence alongside predictions. |
| 💬 | **AI-Powered Explanations** | Groq AI generates natural-language explanations of recognized signs. |
| 🖼️ | **Image Upload** | Supports JPG, PNG, and WEBP image formats. |
| ⚡ | **REST API** | FastAPI handles image processing, inference, and explanation requests. |
| 🔄 | **Lazy Model Loading** | Loads TensorFlow and the trained model when prediction is requested. |
| 📱 | **Responsive Interface** | Provides a modern web interface for interacting with the recognition system. |

---

## 🏗️ Architecture

TrafficVision combines a React frontend, FastAPI backend, ResNet50 classification model, and Groq AI explanation service.

```mermaid
flowchart LR
    U["👤 User"] -->|"Upload image"| F["React + Vite Frontend"]

    F -->|"POST /predict"| B["FastAPI Backend"]

    B -->|"Preprocessed image"| M["ResNet50 Model<br/>TensorFlow / Keras"]

    M -->|"Predicted class + confidence"| B

    B -->|"Explanation request"| G["Groq GPT-OSS"]

    G -->|"Natural-language explanation"| B

    B -->|"JSON response"| F

    F -->|"Display results"| U
```

### Application Workflow

1. The user uploads a traffic sign image through the web interface.
2. The frontend sends the image to the FastAPI backend.
3. The backend loads the trained ResNet50 model when a prediction is requested.
4. The uploaded image is preprocessed for model inference.
5. ResNet50 predicts one of the 43 GTSRB traffic sign categories.
6. The backend returns the predicted class and confidence score.
7. Groq AI generates a human-readable explanation of the recognized sign when requested.
8. The frontend displays the recognition result and explanation.

---

## 🧰 Tech Stack

| Layer | Technology |
|---|---|
| **Programming Language** | Python |
| **Deep Learning Framework** | TensorFlow / Keras |
| **Model Architecture** | ResNet50 |
| **Dataset** | German Traffic Sign Recognition Benchmark (GTSRB) |
| **Numerical Processing** | NumPy |
| **Image Processing** | Pillow (PIL) |
| **Backend** | FastAPI |
| **AI Explanations** | Groq API (GPT-OSS) |
| **LLM Integration** | LangChain Groq |
| **Frontend** | React, Vite |
| **Deployment** | Vercel, FastAPI Cloud |

---

## 🧠 Model Details

TrafficVision uses a trained **ResNet50** architecture for multi-class traffic sign image classification.

### Model Specifications

| Property | Value |
|---|---|
| Architecture | ResNet50 |
| Framework | TensorFlow / Keras |
| Dataset | German Traffic Sign Recognition Benchmark (GTSRB) |
| Number of Classes | 43 |
| Task | Multi-class image classification |
| Input | Traffic sign image |
| Output | Predicted class and confidence score |
| Model Format | `.keras` |

### Trained Model Location

```text
saved_models/
└── 1/
    └── resnet50_model.keras
```

The model is loaded on demand rather than during application startup, helping reduce initial memory consumption.

### Supported Traffic Sign Classes

TrafficVision recognizes all 43 categories from the GTSRB dataset.

<details>
<summary><strong>View all 43 traffic sign classes</strong></summary>

| Class ID | Traffic Sign |
|---:|---|
| 0 | Speed limit (20 km/h) |
| 1 | Speed limit (30 km/h) |
| 2 | Speed limit (50 km/h) |
| 3 | Speed limit (60 km/h) |
| 4 | Speed limit (70 km/h) |
| 5 | Speed limit (80 km/h) |
| 6 | End of speed limit (80 km/h) |
| 7 | Speed limit (100 km/h) |
| 8 | Speed limit (120 km/h) |
| 9 | No passing |
| 10 | No passing for vehicles over 3.5 metric tons |
| 11 | Right-of-way at the next intersection |
| 12 | Priority road |
| 13 | Yield |
| 14 | Stop |
| 15 | No vehicles |
| 16 | Vehicles over 3.5 metric tons prohibited |
| 17 | No entry |
| 18 | General caution |
| 19 | Dangerous curve to the left |
| 20 | Dangerous curve to the right |
| 21 | Double curve |
| 22 | Bumpy road |
| 23 | Slippery road |
| 24 | Road narrows on the right |
| 25 | Road work |
| 26 | Traffic signals |
| 27 | Pedestrians |
| 28 | Children crossing |
| 29 | Bicycles crossing |
| 30 | Beware of ice/snow |
| 31 | Wild animals crossing |
| 32 | End of all speed and passing limits |
| 33 | Turn right ahead |
| 34 | Turn left ahead |
| 35 | Ahead only |
| 36 | Go straight or right |
| 37 | Go straight or left |
| 38 | Keep right |
| 39 | Keep left |
| 40 | Roundabout mandatory |
| 41 | End of no passing |
| 42 | End of no passing by vehicles over 3.5 metric tons |

</details>

---

## 📁 Project Structure

### Backend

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

### Frontend

The frontend is maintained separately and deployed through Vercel.

```text
trafficvision-frontend/
│
├── public/
├── src/
│   ├── components/
│   ├── App.jsx
│   └── main.jsx
│
├── index.html
├── package.json
└── vite.config.js
```

---

## 🚀 Quick Start

Follow these instructions to run the TrafficVision backend locally.

### Prerequisites

- Python 3.10+
- Git
- A [Groq API key](https://console.groq.com/)

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd TrafficVision
```

Replace `YOUR_REPOSITORY_URL` with your actual GitHub repository URL.

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.\venv\Scripts\Activate.ps1
```

**Windows Command Prompt**

```bat
venv\Scripts\activate.bat
```

**Linux / macOS**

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
GROQ_API_KEY=your_groq_api_key_here
```

Replace the placeholder with your actual Groq API key.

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

### 6. Run the Frontend

If you have the frontend repository locally, navigate to its directory:

```bash
cd trafficvision-frontend
```

Install dependencies:

```bash
npm install
```

Configure the backend API URL according to the frontend's environment-variable setup, then start the development server:

```bash
npm run dev
```

---

## 🔐 Environment Variables

### Backend `.env`

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | API key for Groq AI integration |

```env
GROQ_API_KEY=your_groq_api_key_here
```

> ⚠️ Never commit `.env` files or expose API keys in public repositories. Add them to `.gitignore` and configure production secrets through your hosting provider.

---

## 📡 API Reference

TrafficVision provides REST API endpoints through FastAPI.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | API homepage and application status |
| `GET` | `/ping` | Backend health check |
| `POST` | `/predict` | Classifies an uploaded traffic sign image |
| `POST` | `/description` | Generates an AI-powered explanation |

### Interactive API Documentation

FastAPI automatically generates interactive Swagger documentation.

When running locally, visit:

**[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)**

Use the documentation to inspect endpoint parameters, request formats, and response schemas.

---

## 🚀 Deployment

TrafficVision uses separate deployment platforms for the frontend and backend.

| Component | Platform |
|---|---|
| Frontend | Vercel |
| Backend API | FastAPI Cloud |
| AI Explanations | Groq API |

### Production Checklist

Before deploying or updating the application:

- [ ] Configure `GROQ_API_KEY` in backend environment settings.
- [ ] Include the trained ResNet50 model in the backend deployment.
- [ ] Configure CORS to allow requests from the deployed frontend domain.
- [ ] Ensure sufficient memory for TensorFlow and ResNet50 inference.
- [ ] Verify the backend health-check endpoint.
- [ ] Test image uploads and prediction responses.
- [ ] Test AI-generated explanations.
- [ ] Confirm the frontend uses the correct backend API URL.

---

## 🗺️ Roadmap

Potential improvements for future versions of TrafficVision:

- [ ] Real-time traffic sign recognition using a camera.
- [ ] Detection of multiple traffic signs in a single image.
- [ ] Object detection integration.
- [ ] Model optimization for faster inference.
- [ ] Model performance dashboard with accuracy and confusion matrix.
- [ ] Support for additional traffic sign datasets.
- [ ] Multilingual AI-generated explanations.
- [ ] Mobile application integration.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome.

To contribute:

1. Fork the repository.
2. Create a feature branch:

   ```bash
   git checkout -b feature/amazing-feature
   ```

3. Commit your changes:

   ```bash
   git commit -m "Add amazing feature"
   ```

4. Push your branch:

   ```bash
   git push origin feature/amazing-feature
   ```

5. Open a Pull Request.

---

## 📄 License

Distributed under the **MIT License**.

See the `LICENSE` file for details.

---

## 👤 Author

**Safi**  
Data Science & Machine Learning

- 🌐 **Live Application:** [TrafficVision](https://traficvision-hzn85qcxy-acme-4a68.vercel.app)
- 💻 **GitHub:** [@safi-datascientist](https://github.com/safi-datascientist)

---

<div align="center">

**If you found TrafficVision useful, consider giving the project a ⭐**

*TrafficVision · Computer Vision Intelligence · 2026*

</div>
