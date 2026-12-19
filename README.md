# ♻️ Smart Recycling Bin

[![Live Demo](https://img.shields.io/badge/🚀%20Live%20Demo-Streamlit%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://smartrecyclingbin.streamlit.app/)
[![Presentation PDF](https://img.shields.io/badge/📄%20Presentation-PDF-1F7A43?style=for-the-badge)](docs/Smart_Recycling_Bin_Presentation_EN.pdf)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](runtime.txt)

An AI-powered real-time recyclable waste classification web application built with **TensorFlow/Keras (MobileNetV2)**, **OpenCV**, **Streamlit**, and **WebRTC (`streamlit-webrtc`)**.

The system uses a live webcam feed to classify objects into **3 classes** (`recyclable`, `non_recyclable`, and `other`) and simulates an automatic smart recycling bin that opens its lid **only** when recyclable waste is detected with high confidence—preventing contamination from general waste and false triggers from hands or empty backgrounds.

---

## 🌐 Live Demo

Try the web app directly in your browser (no installation required):

👉 **https://smartrecyclingbin.streamlit.app/**

> Click **START** under the **CAMERA** panel, allow webcam access, and hold a recyclable or non-recyclable item in front of the camera to see the bin lid and status lights respond in real time.

---

## 📄 Presentation & Project Guide

You can view or download the full project presentation slides (covering problem statement, dataset preparation, MobileNetV2 training, threshold tuning, evaluation results, and deployment pipeline) directly from this repository:

- 👁️ **[View Presentation on GitHub (PDF)](docs/Smart_Recycling_Bin_Presentation_EN.pdf)**
- 📥 **[Direct Download Presentation (PDF)](https://github.com/Jirameth26/SmartRecyclingBin/raw/main/docs/Smart_Recycling_Bin_Presentation_EN.pdf)**

---

## ✨ Key Features

- **3-Class Waste Classification:** Distinguishes between `recyclable`, `non_recyclable`, and `other` (empty background / hands / unrelated objects) to prevent accidental lid openings.
- **Real-Time Browser Webcam Streaming:** Powered by `streamlit-webrtc` with a mirrored camera view and inference every `0.5s` for smooth performance.
- **Interactive Animated Smart Bin UI:** Custom SVG recycling bin with lid open/close animations and **OPEN / CLOSED** status indicator lights.
- **High-Precision Threshold Control:** Designed around high-confidence lid activation (`0.98` benchmark threshold achieving **98.93% precision**; configured at `0.90` in `app.py` / `recycling_model_config.json` for responsive real-time demo).
- **Cloud-Ready WebRTC Networking:** Supports Cloudflare TURN credentials via Streamlit Secrets for cloud deployment, with automatic Google STUN fallback for local development.

---

## ⚙️ How It Works

```text
01. Camera (WebRTC)
       │
       ▼
02. Preprocess (Mirror → BGR to RGB → Resize 224×224 → MobileNetV2 preprocess_input)
       │
       ▼
03. MobileNetV2 Inference (Predicts probabilities for recyclable / non_recyclable / other)
       │
       ▼
04. Threshold Check (P(recyclable) ≥ Threshold)
       │
       ├── Yes ──▶ 05. OPEN  (Green indicator + open bin lid animation)
       └── No  ──▶ 05. CLOSED (Red indicator + keep lid locked)
```

---

## 📊 Dataset & Model Overview

### Dataset Preparation (52,578 Images)

Stratified **70% / 15% / 15%** split preserving class proportions, with data augmentation (`RandomFlip('horizontal')`, `RandomRotation(0.05)`, `RandomZoom(0.10)`):

| Class | Train (70%) | Validation (15%) | Test (15%) | Total | Share |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `recyclable` | 19,271 | 4,130 | 4,129 | **27,530** | 52.4% |
| `non_recyclable` | 16,972 | 3,637 | 3,638 | **24,247** | 46.1% |
| `other` (background) | 561 | 120 | 120 | **801** | 1.5% |
| **Total** | **36,804** | **7,887** | **7,887** | **52,578** | **100%** |

### Model Architecture & Training

- **Base Model:** MobileNetV2 (Transfer Learning from ImageNet, frozen base) — lightweight and suitable for web or IoT/edge deployment.
- **Handling Class Imbalance:** Balanced class weights (`21.87` for the minority `other` class) so the model reliably detects empty backgrounds and foreign objects.
- **Training Setup:** TensorFlow / Keras on Google Colab GPU, `tf.data.Dataset`, Adam optimizer (`lr = 0.001`), Sparse Categorical Crossentropy, 3 epochs with `EarlyStopping` and `ModelCheckpoint` (best checkpoint at Epoch 2).

### Evaluation Results (Test Set — 7,887 Images)

- **Overall Test Accuracy:** **90.16%**

| Class | Precision (at 0.50) | Recall (at 0.50) | Test Images |
| :--- | ---: | ---: | ---: |
| `non_recyclable` | 91.41% | 87.41% | 3,638 |
| `other` (background) | 82.19% | **100.00%** | 120 |
| `recyclable` | 89.42% | 92.30% | 4,129 |

#### Decision Threshold Tuning (`0.98`)

At the standard `0.50` threshold, `recyclable` precision is `89.42%` (~10% risk of general-waste contamination). Raising the lid-open threshold to **0.98** yields:

- **Precision (accuracy when lid opens):** **98.93%**
- **True Positives (TP):** **1,754**
- **False Positives (FP):** **19** (out of 3,758 non-recyclable & background test images)
- **Recall:** **42.48%** (accepted trade-off to keep the recycling bin uncontaminated)

> **Note:** In the live web demo (`app.py` and `recycling_model_config.json`), the threshold is currently set to `0.90` (90%) for smoother real-time camera interaction. You can adjust `threshold` in `app.py` (e.g., to `0.98`) depending on how strict you want the lid trigger to be.

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.11** (see `runtime.txt`)
- A working webcam and modern web browser

### Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/Jirameth26/SmartRecyclingBin.git
   cd SmartRecyclingBin
   ```

2. **Create and activate a virtual environment**
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate   # macOS / Linux
   # .venv\Scripts\activate    # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Start the Streamlit web app**
   ```bash
   streamlit run app.py
   ```

5. Open the local URL shown in the terminal, click **START** under the **CAMERA** panel, allow browser camera permission, and hold an item in front of the camera.

### Optional: Cloud Deployment (Cloudflare TURN)

When deploying to Streamlit Community Cloud or another remote host, WebRTC connections may require a TURN server. Add your Cloudflare TURN credentials to `.streamlit/secrets.toml`:

```toml
CLOUDFLARE_TURN_KEY_ID = "your-turn-key-id"
CLOUDFLARE_TURN_KEY_API_TOKEN = "your-turn-api-token"
```

If these secrets are not set, the app automatically falls back to Google's public STUN server (`stun:stun.l.google.com:19302`) for local development.

---

## 📁 Project Structure

```text
SmartRecyclingBin/
├── app.py                                    # Streamlit + WebRTC web application
├── recycling_model_3class.keras              # Trained 3-class MobileNetV2 model
├── recycling_model_config.json               # Model metadata (classes, image size, threshold)
├── requirements.txt                          # Python dependencies
├── runtime.txt                               # Python runtime version (3.11)
├── docs/
│   └── Smart_Recycling_Bin_Presentation_EN.pdf  # Project presentation slides (PDF)
└── README.md
```

---

## 🔮 Future Improvements

1. **Expand `other` (Background) Dataset:** Collect more diverse background and non-waste images to further improve robustness across different environments.
2. **Edge Deployment (`.tflite`):** Convert the Keras model to TensorFlow Lite for low-latency inference on embedded boards such as Raspberry Pi connected to a physical servo motor.

---

## 👥 Team

- **Panjapol Suwanarangsee** 
- **Jirameth Juikumjorn** 
- **Sarawut Promkhot** 

**Instructor:** Yamin Thwe 
