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
