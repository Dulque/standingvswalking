# Standing vs. Walking — Human Activity Classification (Deep Learning + Real-Time Video Inference)

A complete computer vision & deep learning project that classifies human activity into **Standing (Static)** (Class `0`) and **Walking** (Class `1`) using **MobileNetV2 transfer learning**, **MediaPipe person-focused cropping**, **TFLite XNNPACK acceleration** (42× faster CPU inference), and **real-time OpenCV video/webcam inference**.

Includes a bonus **MediaPipe 33-point Pose temporal tracker** (`predict_pose.py`) that addresses the classic single-frame ambiguity of standing vs. walking in live video streams.

---

## Architecture

```mermaid
flowchart LR
    A["Dataset (85 Standing / 85 Walking)"] --> B["MediaPipe Person-Focused Crop (224x224)"]
    B --> C["Augmentation & Rescaling (-1 to 1)"]
    C --> D["MobileNetV2 Transfer Learning (ImageNet)"]
    D --> E["GAP + Dropout(0.4) + Dense(1, sigmoid)"]
    E --> F["activity_model.keras & activity_model.tflite"]
    F --> G["OpenCV Video / Webcam Inference"]
    G --> H["Live Prediction + Confidence + FPS"]
```

---

## Dataset Curation

| Version | Standing | Walking | Resolution | Quality Notes |
| --- | ---: | ---: | --- | --- |
| Original (initial dataset) | 101 | 101 | `11–28 × 43–58 px` | Sequential tiny video crops, 8 exact dup groups, 217 near-dup pairs (leakage risk!) |
| Curated v1 | 100 | 100 | `min 300×300 px` | Extracted from Kaggle Human Activity Detection archive, HOG-verified, zero duplicates, but included noisy poses (babies, gym workouts, silhouettes) |
| **Final (`activity_dataset/`)** | **85** | **85** | **`min 300×300 px`** | **Strictly verified upright standing & clear walking photos, 0 corrupt, 0 exact duplicates, 0 cross-class conflicts** |

- **Split:** Exact stratified 80/20 split (`seed=42`) — **68/68 training (136 images)** and **17/17 validation (34 images)**, saved in `outputs/val_files.json`.
- **Person-Focused Cropping:** MediaPipe Pose cropped **163 / 170 (95.9%)** images tightly around the person (`margin=14%`) before resizing to `224 × 224`, reducing reliance on background scenery.

---

## Model & Training Strategy (`train.py`)

- **Base Model:** Pretrained `MobileNetV2` (`weights="imagenet"`, `include_top=False`, `224×224×3`)
- **Built-in Preprocessing:** `Rescaling(1/127.5, offset=-1.0)` inside the model graph (mathematically identical to `mobilenet_v2.preprocess_input`, clean Keras serialization, zero double-normalization bugs in inference).
- **Augmentation (train only):** Random horizontal flip, rotation (`±8%`), zoom (`±12%`), translation (`±6%`), contrast (`±20%`), brightness (`±15%`).
- **Two-Stage Transfer Learning:**
  - **Stage 1 (Feature Extraction):** Base frozen, `Adam(lr=1e-3)`, `Dropout(0.40)`, up to 20 epochs.
  - **Stage 2 (Fine-Tuning):** Last 30 non-BatchNorm layers unfrozen, `Adam(lr=1e-5)`, early stopping (`patience=5`, restored best epoch 4).
- **Deployment Optimization:** Exported to **`activity_model.tflite`** (float32 XNNPACK CPU delegate, `8.47 MB`).

---

## Results

### Validation Progression

| Experiment | Val Accuracy | Val Loss | Standing F1 | Walking F1 | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1 — Curated 100/100 (center crop) | `77.50%` | `0.5267` | `0.8000` | `0.7429` | `0.7714` |
| v2 — Strict 85/85 (center crop) | `82.35%` | `0.3600` | `0.8333` | `0.8125` | `0.8229` |
| **v3 — Strict 85/85 + Person Crop (Final)** | **`82.35%`** | **`0.4318`** | **`0.8235`** | **`0.8235`** | **`0.8235`** |

### Final Confusion Matrix (`val = 34`, rows = True, cols = Predicted)

| | Predicted Standing (0) | Predicted Walking (1) |
| --- | :---: | :---: |
| **True Standing (0)** | **14** | 3 |
| **True Walking (1)** | 3 | **14** |

- **Precision / Recall / F1:** `0.8235` / `0.8235` / `0.8235` on **both** classes (perfectly balanced).
- **Visualizations:**
  - [outputs/training_curves.png](outputs/training_curves.png) — Training vs. validation accuracy & loss
  - [outputs/confusion_matrix.png](outputs/confusion_matrix.png) — Validation confusion matrix
  - [outputs/val_predictions.png](outputs/val_predictions.png) — All 34 unseen validation predictions
  - [outputs/val_cnn_demo.mp4](outputs/val_cnn_demo.mp4) — Annotated video walkthrough on unseen validation images

### CPU Inference Speed Benchmark (`224×224`, Intel CPU)

| Runtime | Latency / Frame | Raw FPS | Speedup |
| --- | ---: | ---: | ---: |
| Keras eager (`model(x)`) | `313.4 ms` | `3.2 FPS` | 1× |
| `@tf.function` compiled | `44.2 ms` | `22.6 FPS` | 7× |
| **TFLite float32 (XNNPACK)** | **`7.4 ms`** | **`135.8 FPS`** | **42×** |

### Background-Bias Sanity Audit (Transparency Check)
Even with person-focused cropping, `activity_dataset/standing/` still contains more studio white-background cutouts than `walking/` (`44` vs `9` images with `>60%` white pixels). On solid blank frames (no person present), `p(walking)` is:
- `blank_white`: `0.2375` | `blank_gray`: `0.2792` | `blank_dark`: `0.3801` | `blank_green`: `0.2661`

Because the training set is web-scraped (full-body outdoor/studio photos), close-up indoor laptop webcams can experience a domain gap. A **live webcam is optional** — the problem statement requires inference on a **video stream** (`.mp4` video file or webcam). Mitigations included in this repo:
1. `outputs/val_cnn_demo.mp4` — reproducible video-stream demo generated from the unseen validation set via `make_demo_video.py`.
2. `predict_pose.py` — bonus temporal 33-point skeleton tracking (immune to white walls, detects both walking across frame and walking in place).

---

## Project Structure

```text
├── activity_dataset/          # Curated 85 standing + 85 walking RGB images
├── outputs/                   # Curves, confusion matrix, val grid, metrics.json, demo video
├── activity_model.keras       # Trained MobileNetV2 Keras model (built-in [-1, 1] rescaling)
├── activity_model.tflite      # Fast XNNPACK TFLite export (8.47 MB)
├── check_dataset.py           # Dataset integrity, resolution & duplicate checker
├── train.py                   # MobileNetV2 two-stage training + eval + TFLite export
├── make_demo_video.py         # Renders annotated outputs/val_cnn_demo.mp4
├── predict_video.py           # Real-time OpenCV inference (cnn / hybrid / motion modes)
├── predict_pose.py            # Bonus MediaPipe 33-point Pose temporal tracker (pose / hybrid)
├── Project_Guide_Standing_vs_Walking.pdf  # Beginner-friendly guide & code walkthrough
├── requirements.txt           # Pinned Python 3.11 dependencies
└── README.md
```

---

## Quick Start

```powershell
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Verify dataset integrity
python check_dataset.py

# 3. Train MobileNetV2 & export TFLite + plots + metrics
python train.py

# 4. Generate annotated demo video from unseen validation set
python make_demo_video.py

# 5. Run real-time inference (pure MobileNetV2 deep learning model)
python predict_video.py --mode cnn --source 0          # live webcam
python predict_video.py --mode cnn --source video.mp4  # video file
python predict_video.py --mode cnn --source image.jpg  # single image

# 6. Bonus: Temporal movement & pose tracking (solves single-frame ambiguity)
python predict_video.py --mode hybrid                  # optical flow + MobileNetV2
python predict_pose.py --mode pose                     # MediaPipe 33-point skeleton
python predict_pose.py --mode hybrid                   # Pose (80%) + MobileNetV2 (20%)
```

**Live webcam controls:** `q`/`ESC` quit · `m` switch mode · `+`/`-` adjust threshold · `r` reset smoothing/trail · `s` save snapshot.

---

## Key Concepts & Limitations (Interview Notes)

- **Why Transfer Learning (MobileNetV2)?** 170 images is too small to train a deep CNN from scratch without severe overfitting. MobileNetV2 reuses ImageNet visual features while staying lightweight enough for real-time CPU inference.
- **Preventing Overfitting:** Zero-duplicate curation, exact stratified split, augmentation, `Dropout(0.40)`, frozen `BatchNormalization` during fine-tuning, and early stopping.
- **Preprocessing Parity:** Both training and inference use RGB order (converting OpenCV's BGR), square aspect-preserving crop, and the model's built-in `[-1, 1]` rescaling layer.
- **Temporal Limitation:** A single still frame cannot always distinguish mid-stride walking from standing (legs close together, person facing away). Future/production extensions include **CNN-LSTM**, **3D CNN**, **optical flow**, or **pose-keypoint sequence classifiers** (demonstrated in `predict_pose.py`).
