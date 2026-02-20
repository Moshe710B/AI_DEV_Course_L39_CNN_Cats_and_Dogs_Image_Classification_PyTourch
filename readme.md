# CNN Cats vs Dogs — Exercise Notebook

A PyTorch exercise comparing two CNN architectures (Shallow vs Deep) on the Microsoft Cats & Dogs dataset, designed to run in Google Colab.

---

## What You Will Learn

- How to build CNN layers from scratch using `nn.Conv2d`, `nn.MaxPool2d`, and `nn.Linear`
- How spatial dimensions shrink through convolution and MaxPooling (with `padding=0`)
- How network depth affects learning capacity and overfitting
- How to read training vs validation loss curves to detect overfitting

---

## Quick Start (Google Colab)

### Step 1 — Open the notebook in Colab

Upload `cnn_cats_dogs.ipynb` to your Google Drive, then open it with Google Colab.
Or use **File → Upload notebook** directly in Colab.

### Step 2 — Set the runtime to GPU

```
Runtime → Change runtime type → Hardware accelerator → T4 GPU → Save
```

### Step 3 — Set up your Kaggle API key

The notebook downloads the dataset automatically using the Kaggle API.
You need a `kaggle.json` credentials file.

1. Go to [https://www.kaggle.com/settings](https://www.kaggle.com/settings)
2. Scroll to **API** → click **Create New Token**
3. A `kaggle.json` file will download — it looks like:
   ```json
   {"username":"your_username","key":"your_api_key"}
   ```
4. When the notebook's Section 1 cell runs, it will prompt you to upload this file.
   Upload your `kaggle.json` when prompted.

### Step 4 — Run All

```
Runtime → Run all   (Ctrl+F9)
```

The notebook will:
- Install dependencies
- Upload your Kaggle credentials
- Download and extract the dataset (~800 MB)
- Sample 2 000 training images and 1 000 validation images
- Train both models for 20 epochs each
- Display side-by-side comparison plots

Total runtime: approximately **15–25 minutes** on a T4 GPU.

---

## Dataset

| Detail | Value |
|--------|-------|
| Name | Microsoft Cats & Dogs Dataset |
| Kaggle slug | `shaunthesheep/microsoft-catsvsdogs-dataset` |
| Total images | ~25 000 |
| Used in this exercise | 3 000 (2 000 train + 1 000 val) |
| Image size | Resized to 150 × 150 px |

**Verified split counts after sampling:**

![Dataset split verification](Dataset3000CatsDogs.jpg)

**Sample training images (denormalized for display):**

![Sample training images](SampleTrainingCatsDogs.jpg)

---

## Models

### Model A — ShallowCNN

| Layer | Output Shape |
|-------|-------------|
| Input | `[B, 3, 150, 150]` |
| Conv(32, 3×3) + ReLU | `[B, 32, 148, 148]` |
| MaxPool(2×2) | `[B, 32, 74, 74]` |
| Conv(64, 3×3) + ReLU | `[B, 64, 72, 72]` |
| MaxPool(2×2) | `[B, 64, 36, 36]` |
| Flatten | `[B, 82944]` |
| Linear(128) + ReLU + Dropout | — |
| Linear(2) | — |

### Model B — DeepCNN

| Layer | Output Shape |
|-------|-------------|
| Input | `[B, 3, 150, 150]` |
| Conv(32, 3×3) + ReLU | `[B, 32, 148, 148]` |
| MaxPool(2×2) | `[B, 32, 74, 74]` |
| Conv(64, 3×3) + ReLU | `[B, 64, 72, 72]` |
| MaxPool(2×2) | `[B, 64, 36, 36]` |
| Conv(128, 3×3) + ReLU | `[B, 128, 34, 34]` |
| MaxPool(2×2) | `[B, 128, 17, 17]` |
| Conv(256, 3×3) + ReLU | `[B, 256, 15, 15]` |
| MaxPool(2×2) | `[B, 256, 7, 7]` |
| Flatten | `[B, 12544]` |
| Linear(256) + ReLU + Dropout | — |
| Linear(2) | — |

**Layer-by-layer shape trace — spatial dimensions shrinking through each block:**

![Architecture shape trace](2DifferentArchitechtures.jpg)

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam (`lr=1e-3`) |
| Loss | CrossEntropyLoss |
| Epochs | 20 |
| Batch size | 32 |
| Seed | 42 |

---

## Results

Training curves after 20 epochs — ShallowCNN (blue) vs DeepCNN (red):

![ShallowCNN vs DeepCNN training curves](ShallowCNNvsDeepCNN.jpg)

| Model | Best Val Accuracy | Best Epoch |
|-------|:-----------------:|:----------:|
| ShallowCNN (A) | 64.8% | 8 |
| DeepCNN (B) | 76.0% | 16 |

---

## Files

```
L39 - CNN Cats and Dogs Image classification/
├── cnn_cats_dogs.ipynb          ← Main exercise notebook
├── readme.md                    ← This file
├── prd.md                       ← Product requirements document
├── kaggle.json                  ← Kaggle API credentials (do not share)
├── Dataset3000CatsDogs.jpg      ← Dataset split verification output
├── SampleTrainingCatsDogs.jpg   ← Sample training image grid
├── 2DifferentArchitechtures.jpg ← Layer-by-layer shape trace (both models)
└── ShallowCNNvsDeepCNN.jpg      ← Training curves comparison plot
```

---

## Discussion Questions (Section 7 of the notebook)

After training, answer these in the notebook:

1. Which model started overfitting first? At which epoch can you see train/val loss diverge?
2. Did the deeper model achieve better validation accuracy? Was the gain worth the extra parameters?
3. Both models use `padding=0`. What would change if you used `padding=1` (SAME padding)?
4. What would you add next — data augmentation, batch normalization, or a larger dataset?

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `401 - Unauthorized` on Kaggle download | Re-upload a fresh `kaggle.json` from your Kaggle account settings |
| `CUDA out of memory` | Reduce batch size from 32 to 16 in the config cell |
| Slow training (no GPU) | Make sure runtime is set to GPU: Runtime → Change runtime type |
| Dataset zip not found | Re-run Section 2 cells; the download may have timed out |
