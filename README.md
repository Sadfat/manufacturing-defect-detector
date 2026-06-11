# 🏭 Automated Quality Control with Transfer Learning
## Manufacturing Defect Detection — Discovery-to-Action (DTA) Framework

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)](https://tensorflow.org)
[![Model](https://img.shields.io/badge/Model-ResNet--50-green)](https://keras.io/api/applications/resnet/)
[![Task](https://img.shields.io/badge/Task-Binary%20Classification-purple)]()
[![Framework](https://img.shields.io/badge/Framework-Discovery--to--Action-red)]()

---

## 📌 Project Overview

This project implements an **automated visual quality control system** for a manufacturing client using Transfer Learning. A pre-trained **ResNet-50** (ImageNet) is adapted — via a "brain swap" — to classify product images as **Defective** or **Non-Defective**, with predictions feeding directly into a **factory automation decision pipeline**.

The entire workflow follows the **Discovery-to-Action (DTA) Framework**:

| Phase | Focus | Key Output |
|-------|-------|-----------|
| 🔍 **Discovery** | Data preparation & augmentation | Robust, generalisation-ready training pipeline |
| 🧠 **Technical** | Model architecture & training | Fine-tuned ResNet-50 classifier |
| ⚙️ **Action** | Inference + factory logic | Automated robotic arm control logic |

---

## 🗂️ Repository Structure

```
transfer_learning_quality_control/
│
├── transfer_learning_quality_control.ipynb  ← Main notebook (all cells executed)
├── README.md                                ← This file
├── requirements.txt                         ← Python dependencies
│
├── dataset/                                 ← Image dataset (download separately)
│   ├── train/
│   │   ├── defective/
│   │   └── non_defective/
│   └── test/
│       ├── defective/
│       └── non_defective/
│
└── outputs/                                 ← Generated during notebook execution
    ├── augmentation_samples.png
    ├── training_curves.png
    ├── evaluation_plots.png
    ├── threshold_analysis.png
    ├── best_qc_model.h5
    ├── qc_defect_detector_final.h5
    └── training_log.csv
```

---

## 📦 Dataset Preparation

### Recommended Dataset
- **MVTec Anomaly Detection Dataset** — [mvtec.com/company/research/datasets](https://www.mvtec.com/company/research/datasets/mvtec-ad)
- Alternatively: any binary-labelled product defect image set (min. 300 images per class recommended)

### Directory Organisation
Images must be placed into the following structure before running the notebook:

```
dataset/train/defective/       ← cracked, scratched, misaligned parts
dataset/train/non_defective/   ← conforming, passing parts
dataset/test/defective/
dataset/test/non_defective/
```

> **Note:** If no dataset is present, the notebook auto-generates a synthetic dataset for pipeline validation.

---

## 🧠 Transfer Learning Workflow

### Step 1 — Preprocessing Pipeline
```python
ImageDataGenerator(
    preprocessing_function = imagenet_normalize,  # μ=[0.485,0.456,0.406], σ=[0.229,0.224,0.225]
    horizontal_flip        = True,
    rotation_range         = 20,
    zoom_range             = 0.15,
    width_shift_range      = 0.10,
    brightness_range       = [0.80, 1.20],
    validation_split       = 0.20
)
```

### Step 2 — Base Model (Frozen Feature Extractor)
```python
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224,224,3))
base_model.trainable = False    # Lock ~23.5M parameters
```

### Step 3 — Custom Classification Head
```
ResNet-50 Feature Extractor (frozen)
    ↓
GlobalAveragePooling2D     # 7×7×2048 → 2048 (no parameters)
    ↓
Dense(256, activation='relu')
    ↓
Dropout(0.4)
    ↓
Dense(1, activation='sigmoid')  → P(defective) ∈ [0, 1]
```

### Step 4 — Training
- Optimiser: Adam (lr=1e-4)
- Loss: Binary Cross-Entropy
- Epochs: up to 15 (EarlyStopping, patience=5)
- Optional fine-tuning: Unfreeze `conv5_block*` layers at lr=1e-5

---

## 📊 Performance Metrics

Evaluated on held-out test set at **decision threshold = 0.85**:

| Metric | Value |
|--------|-------|
| Test Accuracy | *see notebook output* |
| Precision (Defective) | *see notebook output* |
| Recall (Defective) | *see notebook output* |
| ROC AUC | *see notebook output* |

> Results vary based on dataset. Target benchmarks: **Recall ≥ 0.90**, **Precision ≥ 0.85**.

---

## ⚙️ Factory Decision Logic

```
P(defective) ≥ 0.85  →  ⛔ REJECT
                          Activate robotic arm → divert to reject bin
                          Log defect ID + timestamp
                          Alert QC supervisor if 3 consecutive defects

P(defective) < 0.85  →  ✅ PASS
                          Part proceeds on conveyor to next station
```

### Why threshold = 0.85?
In manufacturing QC, the cost of a **missed defect** (False Negative — part escapes to customer)
is significantly higher than the cost of a **false rejection** (False Positive — good part scrapped).
A threshold of 0.85 maximises Recall (catching defects) while maintaining acceptable Precision.
Threshold sensitivity analysis is included in the notebook (Section 3.3).

---

## 🔬 Key Architectural Decisions

### GlobalAveragePooling2D vs. Flatten

| Property | GlobalAveragePooling2D | Flatten |
|----------|----------------------|---------|
| Output size | `(batch, 2048)` | `(batch, 100,352)` |
| Parameters to Dense | ~524K | ~25.7M |
| Overfitting risk | ✅ Low | ⚠️ High |
| Spatial invariance | ✅ Location-agnostic | ❌ Position-sensitive |
| Transfer learning fit | ✅ Excellent | ⚠️ Fragile |

GlobalAveragePooling2D is ideal for defect detection because **defects can appear anywhere on a part** — the model should detect *what* is wrong, not *where* in the fixed pixel grid.

---

## ⚠️ Limitations & Next Steps

| Limitation | Recommended Mitigation |
|------------|------------------------|
| Domain gap (ImageNet → industrial) | Fine-tune more layers; use industrial backbone |
| Class imbalance in real factories | Focal loss, class weighting, oversampling |
| Single binary label | Multi-class classification (scratch, dent, corrosion) |
| Fixed threshold | Calibrate with Platt scaling per defect cost |
| No defect localisation | Add Grad-CAM; upgrade to object detection |
| Production drift | Continuous learning pipeline with monthly retraining |

---

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/transfer_learning_quality_control.git
cd transfer_learning_quality_control

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your dataset to dataset/ (or let notebook generate synthetic images)

# 4. Run the notebook
jupyter notebook transfer_learning_quality_control.ipynb
```

---

## 📚 References

- He, K. et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR.
- Bergmann, P. et al. (2019). *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*. CVPR.
- TensorFlow Keras Applications: [keras.io/api/applications](https://keras.io/api/applications/)

---

## 👤 Author

**Sadiq Abubakar Jibrin Gunda**  
AI Vision Engineer | LobyAI  
Kano State, Nigeria  

---

*Built as part of the LobyAI Applied AI course series — Transfer Learning module.*
