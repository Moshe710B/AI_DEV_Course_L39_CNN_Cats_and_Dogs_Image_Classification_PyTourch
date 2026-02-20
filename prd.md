# PRD: CNN Cats vs Dogs — Google Colab Notebook

## 1. Overview

A self-contained Jupyter notebook exercise that trains and compares two CNN architectures on the Microsoft Cats & Dogs dataset using PyTorch. The primary learning objective is to observe how **network depth** affects training dynamics, generalization, and overfitting — all visualized through side-by-side training curves.

---

## 2. Learning Objectives

By completing the notebook the student will be able to:

| # | Concept | Demonstrated By |
|---|---------|-----------------|
| 1 | CNN building blocks | Writing `nn.Conv2d`, `nn.MaxPool2d`, `nn.Linear` from scratch |
| 2 | MaxPooling behavior | Inspecting feature map dimensions after each pool layer |
| 3 | Effect of depth | Comparing ShallowNet (2 conv) vs DeepNet (4 conv) accuracy curves |
| 4 | Kernel size & padding | Comments + printed output shapes at each layer |
| 5 | Overfitting detection | Reading train vs val loss divergence on the same plot |

---

## 3. Dataset Specification

| Parameter | Value |
|-----------|-------|
| Source | Microsoft Cats & Dogs (Kaggle: `shaunthesheep/microsoft-catsvsdogs-dataset`) |
| Download method | `kaggle datasets download` inside Colab cell (no Drive mount needed) |
| Training set | 1 000 cat images + 1 000 dog images = **2 000 total** |
| Validation set | **1 000 images** (500 cat / 500 dog, sampled from remaining data) |
| Input resolution | Resize to **150 × 150 px** |
| Normalization | Mean `[0.5, 0.5, 0.5]`, Std `[0.5, 0.5, 0.5]` (scales to `[-1, 1]`) |
| Data loader | PyTorch `ImageFolder` + `DataLoader` |

---

## 4. Environment

- **Platform:** Google Colab (GPU runtime — T4)
- **Framework:** PyTorch + torchvision
- **Other dependencies:** `matplotlib`, `numpy`, `kaggle`, `tqdm`
- All installs via `!pip install` cells at the top of the notebook

---

## 5. Notebook Structure

```
Section 0  — Title, learning goals, architecture diagram (Markdown)
Section 1  — Environment setup & package installs
Section 2  — Dataset download & extraction (Kaggle API)
Section 3  — Data preparation
             3a. Directory scan & class counts
             3b. Stratified sampling (2 000 train / 1 000 val)
             3c. torchvision transforms + ImageFolder + DataLoader
             3d. Visualize a grid of 16 sample images
Section 4  — Architecture definitions
             4a. ShallowCNN (Model A)
             4b. DeepCNN   (Model B)
             4c. Print layer-by-layer output shapes for both
Section 5  — Training loop
             5a. Shared train() and evaluate() functions
             5b. Train Model A — 20 epochs, log loss & accuracy per epoch
             5c. Train Model B — 20 epochs, log loss & accuracy per epoch
Section 6  — Side-by-side visualization
             6a. Training loss    (A vs B, same axes)
             6b. Validation loss  (A vs B, same axes)
             6c. Validation accuracy (A vs B, same axes)
Section 7  — Analysis & conclusions (Markdown)
             Student fill-in questions:
             • Which model overfit more? At which epoch?
             • What did adding depth gain/cost?
             • What would you try next?
```

---

## 6. Architecture Specifications

### Model A — ShallowCNN

```
Input: [B, 3, 150, 150]

Conv2d(3  → 32,  kernel=3x3, padding=0, stride=1)  → ReLU  → [B, 32, 148, 148]
MaxPool2d(kernel=2x2, stride=2)                               → [B, 32,  74,  74]

Conv2d(32 → 64,  kernel=3x3, padding=0, stride=1)  → ReLU  → [B, 64,  72,  72]
MaxPool2d(kernel=2x2, stride=2)                               → [B, 64,  36,  36]

Flatten                                                        → [B, 82944]
Linear(82944 → 128)  → ReLU
Dropout(0.5)
Linear(128 → 2)
```

### Model B — DeepCNN

```
Input: [B, 3, 150, 150]

Conv2d(3   →  32, kernel=3x3, padding=0)  → ReLU  → [B,  32, 148, 148]
MaxPool2d(2x2)                                      → [B,  32,  74,  74]

Conv2d(32  →  64, kernel=3x3, padding=0)  → ReLU  → [B,  64,  72,  72]
MaxPool2d(2x2)                                      → [B,  64,  36,  36]

Conv2d(64  → 128, kernel=3x3, padding=0)  → ReLU  → [B, 128,  34,  34]
MaxPool2d(2x2)                                      → [B, 128,  17,  17]

Conv2d(128 → 256, kernel=3x3, padding=0)  → ReLU  → [B, 256,  15,  15]
MaxPool2d(2x2)                                      → [B, 256,   7,   7]

Flatten                                              → [B, 12544]
Linear(12544 → 256) → ReLU
Dropout(0.5)
Linear(256 → 2)
```

> **Why no padding?** Both models use `padding=0` deliberately so the student can observe spatial dimension shrinkage and understand why SAME padding (`padding=1`) is needed to preserve feature map size — a question posed in Section 7.

---

## 7. Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam, lr = 1e-3 |
| Loss | `CrossEntropyLoss` |
| Epochs | 20 |
| Batch size | 32 |
| Device | Auto-detect (`cuda` if available, else `cpu`) |
| Checkpoint | Save best val-accuracy model per architecture |

---

## 8. Visualization Requirements

All plots use `matplotlib`. Section 6 produces **three figures**, each with two subplots side-by-side (Model A left, Model B right), plus a combined overlay:

1. **Training loss** per epoch — overlay both models on one axes
2. **Validation loss** per epoch — overlay both models on one axes
3. **Validation accuracy** per epoch — overlay both models on one axes

Each plot includes:
- Legend identifying each model
- Vertical dashed line at epoch of best val accuracy
- Title, axis labels, grid

---

## 9. Notebook Pedagogical Features

- **Output shape trace cell** — after defining each model, a dedicated cell forwards a dummy tensor and prints every intermediate shape so the student can see exactly how spatial dimensions shrink
- **Parameter count cell** — prints total trainable parameters for each model
- **Section 7 discussion questions** — Markdown cells with blanks the student completes after training (not answered in the notebook)

---

## 10. Success Criteria

| Criterion | Definition |
|-----------|------------|
| Notebook runs end-to-end | Zero errors on a fresh Colab GPU runtime via "Run All" |
| Reproducibility | Fixed `torch.manual_seed(42)` and `random.seed(42)` set at top |
| Dataset correctly split | Verified by printed class counts before training |
| Both models train | Loss decreases for at least the first 5 epochs |
| Plots render | All three comparison plots display inline without error |

---

## 11. Out of Scope

The following are explicitly **excluded** from this notebook to keep focus:
- Data augmentation
- Batch normalization
- Transfer learning
- Hyperparameter search
- Confusion matrix / per-class metrics

These are natural "next exercise" topics and Section 7 will prompt the student to consider them.
