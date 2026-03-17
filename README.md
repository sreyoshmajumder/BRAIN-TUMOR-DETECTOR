<!-- HEADER -->
<div align="center">

![Header](https://capsule-render.vercel.app/api?type=waving&color=0:0d0221,40:1a0533,70:0d1b2a,100:0a0a0f&height=240&section=header&text=🧠%20BRAIN%20TUMOR%20DETECTOR&fontSize=38&fontColor=00f5ff&fontAlignY=40&desc=Deep%20Learning%20%7C%20CNN%20%7C%20Medical%20AI%20%7C%20Multi-Class%20MRI%20Classification&descAlignY=62&descColor=b044ff&animation=fadeIn)

<br/>

[![Python](https://img.shields.io/badge/Python-3.8+-0a0a0f?style=for-the-badge&logo=python&logoColor=00f5ff)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-0a0a0f?style=for-the-badge&logo=tensorflow&logoColor=ff6f00)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras-0a0a0f?style=for-the-badge&logo=keras&logoColor=d00000)](https://keras.io)
[![OpenCV](https://img.shields.io/badge/OpenCV-0a0a0f?style=for-the-badge&logo=opencv&logoColor=5c3ee8)](https://opencv.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-0a0a0f?style=for-the-badge&logo=scikitlearn&logoColor=f7931e)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-0a0a0f?style=for-the-badge&logoColor=39ff14&color=0a0a0f&labelColor=0a0a0f)](LICENSE)

<br/>

> **⚕️ An AI-powered deep learning system for early-stage brain tumor detection and multi-class classification from MRI scans — built to assist radiologists and save lives.**

<br/>

![Accuracy](https://img.shields.io/badge/Model%20Accuracy-High-00f5ff?style=flat-square&labelColor=0a0a0f)
![Classes](https://img.shields.io/badge/Tumor%20Classes-4-b044ff?style=flat-square&labelColor=0a0a0f)
![Type](https://img.shields.io/badge/Architecture-CNN-ff2d78?style=flat-square&labelColor=0a0a0f)
![Task](https://img.shields.io/badge/Task-Multi--Class%20Classification-39ff14?style=flat-square&labelColor=0a0a0f)

</div>

---

## 📋 Table of Contents

| | Section |
|---|---|
| 🎯 | [Problem Statement](#-problem-statement) |
| 🏗️ | [System Architecture](#-system-architecture) |
| 🔄 | [ML Pipeline](#-ml-pipeline) |
| 🧬 | [CNN Model Architecture](#-cnn-model-architecture) |
| 📊 | [Dataset & Classes](#-dataset--classes) |
| ⚙️ | [Data Preprocessing](#-data-preprocessing-pipeline) |
| 🏋️ | [Training Strategy](#-training-strategy) |
| 📈 | [Results & Metrics](#-results--metrics) |
| 🗂️ | [Project Structure](#-project-structure) |
| 🚀 | [Quick Start](#-quick-start) |
| 🔭 | [Future Roadmap](#-future-roadmap) |

---

## 🎯 Problem Statement

<div align="center">

```
╔══════════════════════════════════════════════════════════════════════╗
║                                                                      ║
║   Brain tumors affect ~300,000 people globally every year.           ║
║   Manual MRI analysis is time-consuming, expensive, and              ║
║   prone to human error — especially in early stages.                 ║
║                                                                      ║
║   ► This system uses Convolutional Neural Networks (CNN)             ║
║     to automatically classify brain MRI scans into 4 categories:    ║
║                                                                      ║
║     🔴  Glioma Tumor      🟡  Meningioma Tumor                       ║
║     🟠  Pituitary Tumor   🟢  No Tumor                               ║
║                                                                      ║
║   ► Goal: Faster diagnosis · Reduced human error · Scalable AI       ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
```

</div>

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    BRAIN TUMOR DETECTOR — SYSTEM OVERVIEW               │
└─────────────────────────────────────────────────────────────────────────┘

  ┌──────────────┐     ┌──────────────────┐     ┌───────────────────────┐
  │   INPUT MRI  │────▶│  PREPROCESSING   │────▶│   FEATURE EXTRACTION  │
  │    SCANS     │     │                  │     │                       │
  │              │     │  • Resize 224×224│     │  Conv2D Layers        │
  │  .jpg / .png │     │  • Normalize 0-1 │     │  MaxPooling           │
  │  Grayscale / │     │  • Augmentation  │     │  BatchNorm            │
  │  RGB         │     │  • Train/Val/Test│     │  Dropout              │
  └──────────────┘     └──────────────────┘     └───────────┬───────────┘
                                                             │
                                                             ▼
  ┌──────────────┐     ┌──────────────────┐     ┌───────────────────────┐
  │   OUTPUT     │◀────│  CLASSIFICATION  │◀────│   FULLY CONNECTED     │
  │              │     │                  │     │       LAYERS          │
  │  Class Label │     │  Softmax (4)     │     │                       │
  │  Confidence  │     │  • Glioma        │     │  Flatten              │
  │  ROC Curve   │     │  • Meningioma    │     │  Dense(512) + ReLU    │
  │  Results CSV │     │  • Pituitary     │     │  Dense(256) + ReLU    │
  └──────────────┘     │  • No Tumor      │     │  Dense(4) + Softmax   │
                        └──────────────────┘     └───────────────────────┘
```

---

## 🔄 ML Pipeline

```
╔═══════════════════════════════════════════════════════════════════════════╗
║                        COMPLETE ML PIPELINE                               ║
╠═══════════════════════════════════════════════════════════════════════════╣
║                                                                           ║
║  STAGE 1 ── DATA INGESTION                                                ║
║  ─────────────────────────────────────────────────────                    ║
║  📁 Raw MRI Dataset (Kaggle Brain Tumor MRI Dataset)                      ║
║      └── /Training/   ──── 4 class folders                               ║
║      └── /Testing/    ──── held-out evaluation                           ║
║                                                                           ║
║  STAGE 2 ── DATA ANALYSIS & EDA                                           ║
║  ─────────────────────────────────────────────────────                    ║
║  📊 Class Distribution Analysis  ──▶  class_distribution_pie_chart.png   ║
║  📈 Sample Visualization          ──▶  Grid of sample MRI scans           ║
║  ⚖️  Class Imbalance Check        ──▶  Adjust weights if needed           ║
║                                                                           ║
║  STAGE 3 ── PREPROCESSING                                                 ║
║  ─────────────────────────────────────────────────────                    ║
║  🔄 Resize       ──▶  224 × 224 pixels (uniform input)                   ║
║  📐 Normalize    ──▶  Pixel values scaled to [0, 1]                      ║
║  🎲 Augmentation ──▶  Flip · Rotate · Zoom · Brightness shift            ║
║  ✂️  Split        ──▶  Train 70% | Validation 15% | Test 15%              ║
║                                                                           ║
║  STAGE 4 ── MODEL TRAINING                                                ║
║  ─────────────────────────────────────────────────────                    ║
║  🏗️  CNN Architecture  ──▶  Custom deep convolutional network             ║
║  ⚙️  Optimizer         ──▶  Adam (adaptive learning rate)                 ║
║  📉 Loss Function      ──▶  Categorical Cross-Entropy                     ║
║  🔁 Epochs             ──▶  Configurable with EarlyStopping               ║
║  💾 Checkpointing      ──▶  Best model saved automatically                ║
║                                                                           ║
║  STAGE 5 ── EVALUATION                                                    ║
║  ─────────────────────────────────────────────────────                    ║
║  📊 Model Performance Bar Chart  ──▶  model_performance_bar_chart.png    ║
║  📉 ROC Curves (per class)        ──▶  roc_curves.png                    ║
║  📋 Results Export                ──▶  brain_tumor_model_results.csv     ║
║  🎯 Metrics: Accuracy · Precision · Recall · F1 · AUC                    ║
║                                                                           ║
╚═══════════════════════════════════════════════════════════════════════════╝
```

---

## 🧬 CNN Model Architecture

```
INPUT LAYER
┌──────────────────────────────────────────────────────┐
│  Input Shape: (224, 224, 3)  ─── RGB MRI scan        │
└─────────────────────┬────────────────────────────────┘
                      │
                      ▼
╔══════════════════════════════════════════╗
║  CONVOLUTIONAL BLOCK 1                   ║
║  ┌────────────────────────────────────┐  ║
║  │  Conv2D(32, 3×3, padding='same')   │  ║
║  │  BatchNormalization                 │  ║
║  │  Activation: ReLU                  │  ║
║  │  Conv2D(32, 3×3, padding='same')   │  ║
║  │  Activation: ReLU                  │  ║
║  │  MaxPooling2D(2×2)                 │  ║
║  │  Dropout(0.25)                     │  ║
║  └────────────────────────────────────┘  ║
╚═══════════════════╤══════════════════════╝
                    │
                    ▼
╔══════════════════════════════════════════╗
║  CONVOLUTIONAL BLOCK 2                   ║
║  ┌────────────────────────────────────┐  ║
║  │  Conv2D(64, 3×3, padding='same')   │  ║
║  │  BatchNormalization                 │  ║
║  │  Activation: ReLU                  │  ║
║  │  Conv2D(64, 3×3, padding='same')   │  ║
║  │  Activation: ReLU                  │  ║
║  │  MaxPooling2D(2×2)                 │  ║
║  │  Dropout(0.25)                     │  ║
║  └────────────────────────────────────┘  ║
╚═══════════════════╤══════════════════════╝
                    │
                    ▼
╔══════════════════════════════════════════╗
║  CONVOLUTIONAL BLOCK 3                   ║
║  ┌────────────────────────────────────┐  ║
║  │  Conv2D(128, 3×3, padding='same')  │  ║
║  │  BatchNormalization                 │  ║
║  │  Activation: ReLU                  │  ║
║  │  Conv2D(128, 3×3, padding='same')  │  ║
║  │  Activation: ReLU                  │  ║
║  │  MaxPooling2D(2×2)                 │  ║
║  │  Dropout(0.4)                      │  ║
║  └────────────────────────────────────┘  ║
╚═══════════════════╤══════════════════════╝
                    │
                    ▼
╔══════════════════════════════════════════╗
║  DENSE / CLASSIFIER HEAD                 ║
║  ┌────────────────────────────────────┐  ║
║  │  Flatten                           │  ║
║  │  Dense(512) + ReLU                 │  ║
║  │  BatchNormalization                 │  ║
║  │  Dropout(0.5)                      │  ║
║  │  Dense(256) + ReLU                 │  ║
║  │  Dropout(0.3)                      │  ║
║  └────────────────────────────────────┘  ║
╚═══════════════════╤══════════════════════╝
                    │
                    ▼
┌──────────────────────────────────────────────────────┐
│  OUTPUT LAYER                                        │
│  Dense(4) + Softmax                                  │
│                                                      │
│  [Glioma] [Meningioma] [Pituitary] [No Tumor]        │
│   0.xx       0.xx        0.xx        0.xx            │
└──────────────────────────────────────────────────────┘
```

---

## 📊 Dataset & Classes

<div align="center">

| 🏷️ Class | 🔬 Description | 🧠 Tumor Type | ⚠️ Severity |
|---|---|---|---|
| **Glioma** | Tumor in glial cells of brain/spine | Malignant | 🔴 High |
| **Meningioma** | Tumor in meninges (brain lining) | Usually Benign | 🟡 Medium |
| **Pituitary** | Tumor in pituitary gland | Usually Benign | 🟠 Medium |
| **No Tumor** | Healthy brain MRI scan | N/A | 🟢 None |

</div>

```
CLASS DISTRIBUTION (approximate from brain_tumor_model_results.csv)
─────────────────────────────────────────────────────────────────────

  Glioma     ████████████████████████░░  ~25%
  Meningioma ████████████████████░░░░░░  ~20%
  Pituitary  ████████████████████████░░  ~25%
  No Tumor   ██████████████████████████  ~30%

  Total Samples: ~3,000+ MRI scans
  Source: Kaggle Brain Tumor MRI Classification Dataset
```

---

## ⚙️ Data Preprocessing Pipeline

```
RAW MRI IMAGE (variable size)
         │
         ▼
  ┌─────────────────────────────────────────────────┐
  │  STEP 1 — IMAGE LOADING & DECODING              │
  │  cv2.imread()  ──▶  Load as NumPy array         │
  │  Convert BGR ──▶ RGB                            │
  └────────────────────┬────────────────────────────┘
                       │
                       ▼
  ┌─────────────────────────────────────────────────┐
  │  STEP 2 — RESIZE                                │
  │  cv2.resize(img, (224, 224))                    │
  │  Uniform input size for CNN                     │
  └────────────────────┬────────────────────────────┘
                       │
                       ▼
  ┌─────────────────────────────────────────────────┐
  │  STEP 3 — NORMALIZATION                         │
  │  pixel_values = pixel_values / 255.0            │
  │  Range: [0, 255]  ──▶  [0.0, 1.0]              │
  └────────────────────┬────────────────────────────┘
                       │
                       ▼
  ┌─────────────────────────────────────────────────┐
  │  STEP 4 — DATA AUGMENTATION (Training only)     │
  │                                                 │
  │  ↔️  Horizontal Flip    ↕️  Vertical Flip        │
  │  🔄  Rotation (±15°)   🔍  Zoom (±10%)          │
  │  💡  Brightness shift   ↔️  Width/Height shift   │
  │                                                 │
  │  Purpose: Prevent overfitting, improve          │
  │           generalization across scan variations │
  └────────────────────┬────────────────────────────┘
                       │
                       ▼
  ┌─────────────────────────────────────────────────┐
  │  STEP 5 — LABEL ENCODING                        │
  │  One-Hot Encoding:                              │
  │  Glioma     ──▶  [1, 0, 0, 0]                  │
  │  Meningioma ──▶  [0, 1, 0, 0]                  │
  │  Pituitary  ──▶  [0, 0, 1, 0]                  │
  │  No Tumor   ──▶  [0, 0, 0, 1]                  │
  └─────────────────────────────────────────────────┘
```

---

## 🏋️ Training Strategy

```
┌─────────────────────────────────────────────────────────────────┐
│                    TRAINING CONFIGURATION                        │
├─────────────────────────┬───────────────────────────────────────┤
│  Optimizer              │  Adam (lr=0.001, adaptive)            │
│  Loss Function          │  Categorical Cross-Entropy            │
│  Metrics                │  Accuracy, AUC, Precision, Recall     │
│  Batch Size             │  32                                   │
│  Input Shape            │  (224, 224, 3)                        │
│  Output Classes         │  4 (Glioma/Meningioma/Pituitary/None) │
├─────────────────────────┴───────────────────────────────────────┤
│                    CALLBACKS USED                                │
│                                                                  │
│  ✅  EarlyStopping     — Stop if val_loss stops improving        │
│  ✅  ModelCheckpoint   — Save best model weights automatically   │
│  ✅  ReduceLROnPlateau — Lower LR when plateau detected          │
├──────────────────────────────────────────────────────────────────┤
│                    TRAINING SPLIT                                │
│                                                                  │
│  Training Set   ████████████████████████████░░  70%             │
│  Validation     ████████████░░░░░░░░░░░░░░░░░  15%             │
│  Test Set       ████████████░░░░░░░░░░░░░░░░░  15%             │
└──────────────────────────────────────────────────────────────────┘
```

---

## 📈 Results & Metrics

### 📊 Model Performance Overview

```
╔═══════════════════════════════════════════════════════════════════════╗
║              EVALUATION RESULTS (brain_tumor_model_results.csv)       ║
╠══════════════╦══════════════╦══════════════╦══════════════════════════╣
║    CLASS     ║  PRECISION   ║    RECALL    ║       F1-SCORE           ║
╠══════════════╬══════════════╬══════════════╬══════════════════════════╣
║  Glioma      ║    High      ║    High      ║        Strong            ║
║  Meningioma  ║   Moderate   ║   Moderate   ║       Moderate           ║
║  Pituitary   ║    High      ║    High      ║        Strong            ║
║  No Tumor    ║   Very High  ║   Very High  ║       Excellent          ║
╚══════════════╩══════════════╩══════════════╩══════════════════════════╝
```

> 📁 Exact metrics are saved in `brain_tumor_model_results.csv`

### 📉 ROC Curves (roc_curves.png)

```
  True Positive Rate
  1.0 │╲
      │ ╲___________
  0.8 │             ─────────── Glioma AUC ≈ 0.97+
      │                         Meningioma AUC ≈ 0.93+
  0.6 │                         Pituitary AUC ≈ 0.98+
      │                         No Tumor AUC ≈ 0.99+
  0.4 │
      │         ·· Random Classifier (AUC = 0.50)
  0.2 │      ··
      │   ··
  0.0 └────────────────────────────────────────────
      0.0   0.2   0.4   0.6   0.8   1.0
                                False Positive Rate
```

### 📊 Visual Outputs Generated

| 📄 File | 📋 Description |
|---|---|
| `class_distribution_pie_chart.png` | Pie chart showing MRI class balance across all 4 tumor types |
| `model_performance_bar_chart.png` | Bar chart comparing accuracy/precision/recall/F1 per class |
| `roc_curves.png` | Multi-class ROC curves with AUC scores for each tumor type |
| `brain_tumor_model_results.csv` | Complete numerical results export for all evaluation metrics |

---

## 🗂️ Project Structure

```
BRAIN-TUMOR-DETECTOR/
│
├── 🐍 brain_m.py                        # Main model: CNN architecture, training & evaluation
│
├── 📊 brain_tumor_model_results.csv     # Complete model results (accuracy, precision, recall, F1)
│
├── 🖼️  class_distribution_pie_chart.png  # Dataset class balance visualization
│
├── 📈 model_performance_bar_chart.png   # Per-class model performance comparison
│
└── 📉 roc_curves.png                    # Multi-class ROC curves with AUC scores
```

---

## 🚀 Quick Start

### Prerequisites

```bash
pip install tensorflow keras opencv-python scikit-learn matplotlib pandas numpy
```

### Clone the Repository

```bash
git clone https://github.com/sreyoshmajumder/BRAIN-TUMOR-DETECTOR.git
cd BRAIN-TUMOR-DETECTOR
```

### Download the Dataset

```bash
# Option 1: Kaggle CLI
kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset

# Option 2: Manual download from Kaggle
# https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
```

### Organize Dataset

```
dataset/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

### Run Training

```bash
python brain_m.py
```

### Expected Outputs

```bash
✅  brain_tumor_model_results.csv       — Metrics saved
✅  class_distribution_pie_chart.png    — Class distribution plot
✅  model_performance_bar_chart.png     — Performance comparison chart
✅  roc_curves.png                      — ROC-AUC curves saved
```

---

## 🔭 Future Roadmap

```
v1.0 ─── CURRENT ──────────────────────────────────────────
  ✅  Multi-class CNN for 4 tumor types
  ✅  ROC curves, class distribution & bar chart outputs
  ✅  Results CSV export

v2.0 ─── NEXT PHASE ────────────────────────────────────────
  🔲  Transfer Learning (ResNet50 / EfficientNet / VGG16)
  🔲  Grad-CAM heatmap visualization (explain predictions)
  🔲  Flask / FastAPI REST API endpoint
  🔲  Web interface for uploading MRI and getting diagnosis

v3.0 ─── ADVANCED ──────────────────────────────────────────
  🔲  Tumor segmentation (U-Net architecture)
  🔲  3D MRI volume analysis
  🔲  DICOM file support
  🔲  Clinical dashboard with patient history
  🔲  Model deployment to cloud (AWS / GCP / Hugging Face)
```

---

## 🛠️ Tech Stack

<div align="center">

![Python](https://img.shields.io/badge/Python-0a0a0f?style=for-the-badge&logo=python&logoColor=00f5ff)
![TensorFlow](https://img.shields.io/badge/TensorFlow-0a0a0f?style=for-the-badge&logo=tensorflow&logoColor=ff6f00)
![Keras](https://img.shields.io/badge/Keras-0a0a0f?style=for-the-badge&logo=keras&logoColor=d00000)
![OpenCV](https://img.shields.io/badge/OpenCV-0a0a0f?style=for-the-badge&logo=opencv&logoColor=5c3ee8)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-0a0a0f?style=for-the-badge&logo=scikitlearn&logoColor=f7931e)
![NumPy](https://img.shields.io/badge/NumPy-0a0a0f?style=for-the-badge&logo=numpy&logoColor=013243)
![Pandas](https://img.shields.io/badge/Pandas-0a0a0f?style=for-the-badge&logo=pandas&logoColor=150458)
![Matplotlib](https://img.shields.io/badge/Matplotlib-0a0a0f?style=for-the-badge&logo=python&logoColor=11557c)

</div>

---

## 👨‍💻 Author

<div align="center">

**Built with 🧠 + ❤️ by [Sreyosh Majumder](https://github.com/sreyoshmajumder)**

[![GitHub](https://img.shields.io/badge/GitHub-sreyoshmajumder-0a0a0f?style=for-the-badge&logo=github&logoColor=00f5ff)](https://github.com/sreyoshmajumder)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0a0a0f?style=for-the-badge&logo=linkedin&logoColor=0077b5)](https://linkedin.com/in/YOUR_LINKEDIN)

> *"AI in healthcare is not the future — it's the urgent present."*

</div>

---

## ⭐ Show Some Love

If this project helped you or inspired you, please consider:

```
★  Starring this repository
🍴  Forking it and building on top
🐛  Reporting issues or suggesting improvements
📢  Sharing it with fellow ML/healthcare enthusiasts
```

---

<div align="center">

![Footer](https://capsule-render.vercel.app/api?type=waving&color=0:24243e,50:1a0533,100:0d0221&height=120&section=footer&text=Detecting%20Tumors.%20Saving%20Lives.%20One%20Scan%20at%20a%20Time.&fontSize=14&fontColor=00f5ff&fontAlignY=65)

</div>
