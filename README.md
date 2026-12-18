# Multi-Temporal U-Net for Landsat 8 Cloud Mask Reconstruction (Nairobi, Kenya)

A deep learning image reconstruction model (`2013_2019_satellite_image_reconstruction_model.keras`) trained to reconstruct cloud- and shadow-occluded pixels in **Landsat 8 Collection 2 Level-2** satellite imagery over **Nairobi County, Kenya (2013-2019)** using season-matched historical median composites.

## Model Overview

| Attribute | Specification |
| :--- | :--- |
| **Model File** | `2013_2019_satellite_image_reconstruction_model.keras` |
| **Architecture** | 5-Level Encoder–Decoder U-Net (`Conv2D` + `Dropout(0.2)` + `Conv2DTranspose`) |
| **Input Shape** | `(256, 256, 15)` — Masked Target (7) + Binary Validity Mask (1) + Seasonal Median (7) |
| **Output Shape** | `(256, 256, 7)` — `BLUE, GREEN, RED, NIR, SWIR1, SWIR2, TEMPERATURE` |
| **Training Dataset** | 7,105 Landsat 8 spatial patches (`256 × 256` at 30 m resolution, 2013–2019) |
| **Loss Function** | Weighted Masked L1 Loss (`6 × Hole MAE + 1 × Clear MAE`) |
| **Best Validation Hole MAE** | `0.0262` (Epoch 24) |
| **Best Validation Weighted Loss** | `0.1725` (Epoch 24) |

## What Is Inside This Repository?

- **`2013_2019_satellite_image_reconstruction_model.keras`** - The trained deep learning model.
- **`predict.py`** - Python inference script for processing satellite imagery and exporting reconstructed GeoTIFFs.
- **`requirements.txt`** - Python packages required to run the inference script.
- **`model history.xlsx`** - Training and validation metrics recorded across 25 epochs.

## Model Performance

- **Input:** A `256 × 256` satellite patch with 15 channels: 7 cloud-masked target bands, 1 binary validity mask and 7 seasonal median reference bands.
- **Output:** A `256 × 256` reconstructed satellite patch containing 7 bands: `BLUE, GREEN, RED, NIR, SWIR1, SWIR2, TEMPERATURE`.
- **Validation Cloud-Hole MAE:** `0.0262`, achieved at Epoch 24.
- **Best Validation Weighted Loss:** `0.1725`, achieved at Epoch 24.

---

## How to Download and Use This Model

### Step 1: Download the Repository

You can download the project files using either of the following options.

**Option A - Download ZIP**

1. Open this GitHub repository.
2. Click the green **`<> Code`** button near the top right.
3. Select **Download ZIP**.
4. Extract the downloaded ZIP folder onto your computer.

**Option B - Clone Using Git**

Open your terminal, Command Prompt or PowerShell and run:

```bash
git clone https://github.com/romanajacky/nairobi-landsat-cloud-removal.git
cd nairobi-landsat-cloud-removal
```

### Step 2: Install Required Python Libraries

Open your terminal inside the downloaded or cloned project folder.

Run:

```bash
pip install -r requirements.txt
```

This installs the Python dependencies required by the inference script.

### Step 3: Reconstruct Cloud-Masked Areas in a Satellite Image

To reconstruct cloud-masked areas in a Nairobi Landsat 8 GeoTIFF, prepare two georeferenced `.tif` files covering the **same geographical area, spatial extent, resolution and grid**.

**Input 1: Cloud-Masked Landsat Image**

File name: `nairobi_masked.tif`

This input contains eight bands in the following order:

1. `BLUE`
2. `GREEN`
3. `RED`
4. `NIR`
5. `SWIR1`
6. `SWIR2`
7. `QA_PIXEL`
8. `TEMPERATURE`

The `QA_PIXEL` band provides the quality information used to identify cloud and cloud-shadow pixels.

**Input 2: Clean Seasonal Median Reference**

File name: `seasonal_median.tif`

This image contains the same eight bands (`BLUE, GREEN, RED, NIR, SWIR1, SWIR2, QA_PIXEL, TEMPERATURE`) as the target image.

It provides season-matched historical spectral and thermal information to support the reconstruction of missing pixel values.

**Run the Reconstruction Script**

After preparing both input files, run the following command from your project directory:

```bash
python predict.py --cloudy nairobi_masked.tif --median seasonal_median.tif --output nairobi_reconstructed.tif
```

You can replace the input and output file names with the names of your own GeoTIFF files.

**Output**

The reconstructed satellite image will be saved as:

`nairobi_reconstructed.tif`

The output contains seven reconstructed spectral and thermal bands and can be opened in GIS software such as QGIS or ArcGIS.

### How Blending Works

The reconstruction workflow is designed to distinguish between valid observations and missing cloud-affected pixels.

- **Clear Pixels:** Original valid pixels are retained unchanged in the reconstructed output.
- **Cloud Pixels:** Pixels identified as cloud-affected are reconstructed using the trained U-Net model.
- **Cloud-Shadow Pixels:** Pixels identified as cloud-shadow-affected are reconstructed using the model.
- **Physical Values:** Model predictions are converted back to the intended physical data scale before export.

The resulting GeoTIFF is intended for further visualization and analysis in GIS and remote-sensing applications.

---

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Rasterio
- Google Earth Engine
- Landsat 8 Collection 2 Level-2

## Repository

**GitHub:** https://github.com/romanajacky/nairobi-landsat-cloud-removal

## Project Scope

This project demonstrates the application of deep learning and multi-temporal satellite imagery for reconstructing cloud- and shadow-affected Landsat observations over Nairobi County, Kenya.

It provides an experimental workflow for exploring how historical seasonal imagery can support satellite-image reconstruction and subsequent geospatial analysis.
