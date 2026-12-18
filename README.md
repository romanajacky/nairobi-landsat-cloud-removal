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

## Installation

```bash
git clone https://github.com
cd nairobi-landsat-cloud-removal
pip install -r requirements.txt
```

## Usage

Provide an 8-band cloudy Landsat 8 GeoTIFF (`BLUE, GREEN, RED, NIR, SWIR1, SWIR2, QA_PIXEL, TEMPERATURE`) and a matching seasonal median GeoTIFF covering the same extent:

```bash
python predict.py \
  --cloudy path/to/cloudy_nairobi.tif \
  --median path/to/seasonal_median.tif \
  --output nairobi_cloud_free.tif
```

### How Blending Works
* **Clear Pixels (`QA_PIXEL` clear):** Retained 100% unchanged from the original Landsat 8 observation.
* **Cloud & Shadow Pixels (`QA_PIXEL` bits 3 & 4):** Reconstructed by the U-Net and reverse-scaled back to physical surface reflectance and Kelvin temperature.
