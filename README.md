# Multi-Temporal U-Net for Landsat 8 Cloud Mask Reconstruction (Nairobi, Kenya)

A deep learning image reconstruction model (`2013_2019_satellite_image_reconstruction_model.keras`) trained to reconstruct cloud- and shadow-occluded pixels in **Landsat 8 Collection 2 Level-2** satellite imagery over **Nairobi County, Kenya (2013–2019)** using season-matched historical median composites.

## Model Overview

| Attribute | Specification |
| :--- | :--- |
| **Model File** | `2013_2019_satellite_image_reconstruction_model.keras` |
| **Architecture** | 5-Level Encoder–Decoder U-Net (`Conv2D` + `Dropout(0.2)` + `Conv2DTranspose`) |
| **Input Shape** | `(256, 256, 15)` — Masked Target (`7`) + Binary Cloud/Footprint Mask (`1`) + Seasonal Median (`7`) |
| **Output Shape** | `(256, 256, 7)` — `BLUE, GREEN, RED, NIR, SWIR1, SWIR2, TEMPERATURE` |
| **Training Dataset** | 7,105 Landsat 8 spatial patches (`256 × 256` at 30m resolution, 2013–2019) |
| **Loss Function** | Weighted Masked L1 Loss (`6 × Hole MAE + 1 × Clear MAE`) |
| **Best Validation Hole MAE** | `0.0262` (Epoch 24) |
| **Best Validation Weighted Loss** | `0.1725` (Epoch 24) |

## What Is Inside This Repository?

* **`2013_2019_satellite_image_reconstruction_model.keras`** - The trained AI model.
* **`predict.py`** - The Python script that masks clouds via `QA_PIXEL`, runs the AI model, and exports the reconstructed satellite image.
* **`requirements.txt`** - The list of Python packages needed to run the script.
* **`model_history.xlsx`** - The training and validation accuracy scores across 25 epochs.

## Model Performance

* **Input:** `256 × 256` satellite patch with 15 layers (7 cloud-masked target bands + 1 binary validity mask + 7 seasonal median bands)
* **Output:** `256 × 256` reconstructed satellite patch with 7 clean bands (`BLUE, GREEN, RED, NIR, SWIR1, SWIR2, TEMPERATURE`)
* **Validation Cloud-Hole Error (MAE):** `0.0262` (reached at Epoch 24)

---

## How to Download and Use This Model

### Step 1: Download the Files

**Option A - Download ZIP:**
1. On this GitHub page, click the green **`<> Code`** button near the top right.
2. Click **Download ZIP** and extract (unzip) the folder onto your computer.

**Option B - Using Git in Terminal:**
```bash
git clone https://github.com
cd nairobi-landsat-cloud-removal
```

### Step 2: Install Required Python Libraries
1. Open your **Terminal** (or **Command Prompt** / **PowerShell** on Windows) inside the unzipped folder.
2. Run this command to install the needed tools:
   ```bash
   pip install -r requirements.txt
   ```

### Step 3: Reconstruct Cloud-Masked Areas in a Satellite Image
To fill cloud-masked gaps in a Nairobi Landsat 8 GeoTIFF, you need two 8-band `.tif` files (`BLUE, GREEN, RED, NIR, SWIR1, SWIR2, QA_PIXEL, TEMPERATURE`) covering the same area:
1. A **Landsat 8 satellite image** (`nairobi_masked.tif`) - `predict.py` uses `QA_PIXEL` (Band 7) to mask out clouds and cloud shadows automatically.
2. A **clean seasonal median image** (`seasonal_median.tif`) - used as a reference for the missing terrain.

Run this command in your terminal (replacing the file names with your actual `.tif` files):

```bash
git clone https://github.com
cd nairobi-landsat-cloud-removal
pip install -r requirements.txt
```

### How Blending Works
* **Clear Pixels (`QA_PIXEL` clear):** Retained 100% unchanged from the original Landsat 8 observation.
* **Cloud & Shadow Pixels (`QA_PIXEL` bits 3 & 4):** Reconstructed by the U-Net and reverse-scaled back to physical surface reflectance and Kelvin temperature.
