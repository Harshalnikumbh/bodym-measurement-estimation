# BodyM — Body Measurement Estimation from Silhouette Images

A deep learning pipeline that predicts 13 body measurements from front and side silhouette images, combined with height, weight, and gender metadata.

---

## Overview

BodyM trains a dual-branch convolutional neural network to regress body measurements directly from silhouette image pairs. The model fuses visual features from front and side views with a lightweight metadata encoder, enabling accurate per-subject predictions without physical contact or manual tape measurements.

---

## Results

| Metric | Value |
|---|---|
| Mean MAE (validation set) | 1.22 cm |
| Best validation loss | 0.062 (Huber) |
| Best epoch | 24 / 30 |
| Dataset size | 2018 subjects |
| Train / Val split | 1715 / 303 |

### Training Curve

| Epoch | Train Loss | Val Loss | MAE (cm) |
|---|---|---|---|
| 1 | 0.388 | 0.188 | 2.42 |
| 5 | 0.172 | 0.121 | 1.83 |
| 6 (unfrozen) | 0.168 | 0.100 | 1.59 |
| 11 | 0.123 | 0.078 | 1.41 |
| 17 | 0.105 | 0.074 | 1.31 |
| 24 | 0.097 | **0.062** | **1.22** |
| 30 | 0.093 | 0.072 | 1.34 |

### Inference Example

The image below shows a sample inference on a validation subject (175 cm, 70 kg, male). Front and side silhouettes are fed to the model alongside metadata, producing 13 predicted measurements.

![Inference Example](inference_example.png)

**Sample predictions vs. typical ground-truth range for a 175 cm male:**

| Measurement | Predicted | Typical Range |
|---|---|---|
| Ankle | 25.1 cm | 22 – 28 cm |
| Arm-Length | 50.8 cm | 48 – 56 cm |
| Bicep | 28.7 cm | 25 – 38 cm |
| Calf | 38.2 cm | 33 – 43 cm |
| Chest | 95.7 cm | 88 – 108 cm |
| Forearm | 25.9 cm | 24 – 31 cm |
| Hip | 100.8 cm | 90 – 110 cm |
| Leg-Length | 80.5 cm | 74 – 88 cm |
| Shoulder-Breadth | 35.1 cm | 33 – 42 cm |
| Shoulder-To-Crotch | 65.6 cm | 60 – 72 cm |
| Thigh | 54.9 cm | 48 – 64 cm |
| Waist | 80.7 cm | 72 – 98 cm |
| Wrist | 16.6 cm | 15 – 19 cm |

---

## Architecture

The model (`BodyMNet`) consists of three components fused through a learned gating mechanism:

**ResNetEncoder (x2)** — One encoder per view (front, side). Built on a pretrained ResNet-34 backbone with Squeeze-and-Excitation (SE) attention blocks on the last two residual stages. Dual pooling (average + max) is applied before concatenation, yielding a 1024-dim feature vector per view.

**MetaEncoder** — Processes height and weight through a two-layer MLP with BatchNorm and GELU activations, and gender through a separate lightweight branch. Outputs an 80-dim embedding.

**Fusion + Regression Head** — Front, side, and meta features are concatenated (2128-dim total) and passed through a soft attention gate (element-wise sigmoid). A three-block MLP with BatchNorm, GELU, and cascading dropout produces the final 13-dim measurement vector.

**Training strategy:**
- Phase 1 (epochs 1-5): Backbones frozen, head and meta encoder only
- Phase 2 (epochs 6-30): Full fine-tune with differential learning rates (backbone LR = 10x lower)
- Loss: Smooth L1 (Huber)
- Optimizer: AdamW with cosine annealing scheduler
- Early stopping: patience = 8 epochs

---

## Dataset

**BodyM Dataset** — A large-scale body measurement dataset containing paired front and side silhouette images alongside ground-truth anthropometric measurements collected via structured-light 3D scanning.

- 2018 subjects (train split used in this project)
- 13 measurement targets: ankle, arm-length, bicep, calf, chest, forearm, hip, leg-length, shoulder-breadth, shoulder-to-crotch, thigh, waist, wrist
- Metadata: height (cm), weight (kg), gender
- Images: binary silhouette masks, stored as PNG
- Subject-to-image mapping: `subject_to_photo_map.csv` (each subject has multiple photo sessions)

The dataset is not included in this repository. To obtain access, refer to the original BodyM dataset release.

---

## Repository Structure

```
bodym/
├── notebook.ipynb          # Main Colab notebook (all cells)
├── README.md
└── requirements.txt
```

The full pipeline is implemented as a single self-contained Google Colab notebook. Cell order is described below.

---

## Notebook Cell Order

| # | Purpose |
|---|---|
| 1 | GPU check |
| 2 | Package installation |
| 3 | Google Drive mount |
| 4 | Imports |
| 5 | Config (`CFG`) |
| 6 | Load and merge `hwg_metadata.csv` + `measurements.csv` into `df_raw` |
| 7 | Define `MEAS_COLS` (13 targets) |
| 8 | Helper functions: `make_transforms` |
| 9 | `BodyMDataset` class |
| 10 | `build_loaders` function |
| 11 | `visualize_sample` function |
| 12 | `SEBlock` + `ResNetEncoder` |
| 13 | `MetaEncoder` |
| 14 | `BodyMNet` + model init |
| 15 | `train_one_epoch`, `validate`, `mae_in_cm` |
| 16 | Training loop |
| 17 | `load_model_for_inference`, `predict`, `display_prediction` |
| 18 | Real-photo inference (rembg background removal + prediction) |

---

## Technology Stack

| Component | Library / Tool |
|---|---|
| Deep learning framework | PyTorch 2.x |
| CNN backbones | torchvision (ResNet-18/34) |
| Image augmentation | torchvision.transforms |
| Data preprocessing | scikit-learn (StandardScaler) |
| Data manipulation | pandas, numpy |
| Background removal (inference) | rembg, onnxruntime |
| Visualization | matplotlib |
| Training environment | Google Colab (T4 GPU) |
| Dataset storage | Google Drive |

---

## Setup

```bash
pip install torch torchvision torchaudio
pip install timm albumentations pandas scikit-learn matplotlib Pillow tqdm
pip install "rembg[cpu]" onnxruntime
```

Set dataset paths in `Config`:

```python
class Config:
    DATASET_ROOT = Path('/content/drive/MyDrive/BodyM')
    TRAIN_DIR    = DATASET_ROOT / 'train'
    MODEL_SAVE   = Path('/content/drive/MyDrive/bodym_model.pth')
    BACKBONE     = 'resnet34'
    EPOCHS       = 30
    BATCH_SIZE   = 16
    LR           = 3e-4
```

---

## Inference on Real Photos

The pipeline accepts regular photographs of a person and automatically converts them to silhouette masks using background removal before running the model.

```python
# Upload front and side photos via Colab file dialog
# Set subject metadata
SUBJECT_HEIGHT = 165.0   # cm
SUBJECT_WEIGHT = 60.0    # kg
SUBJECT_GENDER = 'female'

# Pipeline: photo -> silhouette mask -> model -> predicted measurements
```

For best results, photograph the subject against a plain light-coloured background with arms slightly away from the body and full body in frame.

---

## Expected Performance by Measurement

Mean absolute error varies by measurement type. Circumference measurements (chest, waist, hip) are typically predicted within 1-2 cm. Length measurements (arm-length, leg-length) have slightly higher variance due to pose sensitivity.

---

## Notes

- Height from `measurements.csv` is dropped during training; height from `hwg_metadata.csv` (in cm) is used as a meta input feature instead
- Each subject has multiple silhouette images across sessions; the pipeline selects the first valid front+side pair per subject
- Colab sessions disconnect after inactivity; use the stay-awake JavaScript snippet if running long training jobs from Drive
- Copying the dataset to `/content/` local storage before training reduces epoch time from ~10 min to ~2 min on T4
