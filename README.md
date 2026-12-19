# Multi-Temporal U-Net for Landsat 8 Cloud Mask Reconstruction (Nairobi, Kenya)

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?logo=streamlit&logoColor=white)](https://nairobi-landsat-cloud-removal-hly5vpd8o3kcazjqnmb8qm.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Landsat 8](https://img.shields.io/badge/Satellite-Landsat%208-blue)](https://www.usgs.gov/landsat-missions)

A deep learning image reconstruction application using **Multi-Temporal U-Net** to reconstruct cloud- and shadow-occluded areas in **Landsat 8** satellite imagery over **Nairobi County, Kenya**.

The model pairs a cloudy or cloud-masked Landsat 8 scene with a clean seasonal median composite to reconstruct missing surface reflectance and land surface temperature layers while retaining valid clear-sky observations.

- 🌐 **Live Application:** [Nairobi Landsat 8 Cloud Mask Reconstruction](https://nairobi-landsat-cloud-removal-hly5vpd8o3kcazjqnmb8qm.streamlit.app/)
- 💻 **GitHub Repository:** [romanajacky/nairobi-landsat-cloud-removal](https://github.com/romanajacky/nairobi-landsat-cloud-removal)

---

## 📋 Table of Contents

1. [Model Overview](#1-model-overview)
2. [Training Dataset and Performance](#2-training-dataset-and-performance)
3. [Repository Contents](#3-repository-contents)
4. [Live Application](#4-live-application)
5. [Input Data Requirements](#5-input-data-requirements)
6. [Image Reconstruction Workflow](#6-image-reconstruction-workflow)
7. [Reconstruction and Blending](#7-reconstruction-and-blending)
8. [Installation and Local Setup](#8-installation-and-local-setup)
9. [Streamlit Configuration](#9-streamlit-configuration)
10. [Google Earth Engine Data Preparation](#10-google-earth-engine-data-preparation)
11. [Output](#11-output)
12. [Technologies Used](#12-technologies-used)
13. [Limitations](#13-limitations)
14. [Citation](#14-citation)
15. [License](#15-license)

---

## 1. Model Overview

The project is based on the architecture of a 5-level Encoder-Decoder U-Net, which is applied for the reconstruction of multispectral and thermal satellite images.

The network learns spatial and temporal relationships between cloudy Landsat 8 images and season-matched reference composites to reconstruct areas that are hidden by clouds or removed during cloud masking.

### Architecture Specifications

| Parameter | Specification |
| :--- | :--- |
| **Architecture** | 5-Level Encoder–Decoder U-Net |
| **Core Layers** | `Conv2D` · `Dropout(0.2)` · `Conv2DTranspose` |
| **Input Patch Shape** | `(256, 256, 15)` |
| **Output Patch Shape** | `(256, 256, 7)` |

### Model Input (`15` Channels)

| Input Component | Channels | Description |
| :--- | :---: | :--- |
| **Target Image Physical Bands** | `7` | Cloudy target reflectance and thermal layers |
| **Validity Mask** | `1` | Binary clear-sky versus missing/cloud mask |
| **Seasonal Reference Physical Bands** | `7` | Clean season-matched reference median layers |
| **Total** | **`15`** | Stacked along the channel axis |

The seven bands are:

1. `BLUE`
2. `GREEN`
3. `RED`
4. `NIR`
5. `SWIR1`
6. `SWIR2`
7. `TEMPERATURE`

> [!NOTE]
> The `QA_PIXEL` band is used during preprocessing to detect cloud and cloud-shadow pixels (`bits 3 & 4`). It is not included among the seven reconstructed output bands.

### Model Output (`7` Channels)

The model outputs seven reconstructed physical bands with shape `(256, 256, 7)`:

```text
BLUE, GREEN, RED, NIR, SWIR1, SWIR2, TEMPERATURE
```

---

## 2. Training Dataset and Performance

The model was trained on multi-temporal **Landsat 8 Collection 2 Level-2** imagery covering **Nairobi County, Kenya (2013–2019)**.

### Training Dataset

| Parameter | Description |
| :--- | :--- |
| **Satellite Sensor** | Landsat 8 (`Collection 2 Level-2`) |
| **Study Area** | Nairobi County, Kenya |
| **Study Period** | 2013–2019 |
| **Spatial Resolution** | 30 metres |
| **Patch Dimensions** | `256 × 256` pixels |
| **Total Spatial Patches** | `7,105` |
| **Input / Output Channels** | `15` → `7` |

### Training Loss Configuration

The network was trained using a **Weighted Masked L1 Loss** function that prioritizes reconstruction fidelity inside occluded cloud holes while maintaining stability over clear-sky pixels:

$$\mathcal{L} = 6 \times \text{MAE}_{\text{hole}} + 1 \times \text{MAE}_{\text{clear}}$$

### Validation Performance

| Metric | Best Result | Epoch |
| :--- | :---: | :---: |
| **Validation Hole MAE** | `0.0262` | `24` |
| **Validation Weighted Loss** | `0.1725` | `24` |

---

## 3. Repository Contents

```text
nairobi-landsat-cloud-removal/
│
├── .streamlit/
│   └── config.toml                                          # Streamlit server upload configuration
│
├── streamlit_app.py                                         # Interactive web application
├── predict.py                                               # Standalone CLI inference script
├── requirements.txt                                         # Python dependencies
├── 2013_2019_satellite_image_reconstruction_model.keras     # Trained Multi-Temporal U-Net model
├── model history.xlsx                                       # 25-epoch training and validation logs
├── LICENSE                                                  # MIT License
└── README.md                                                # Project documentation
```

### Main Files

| File | Description |
| :--- | :--- |
| `streamlit_app.py` | Interactive Streamlit web application for uploading GeoTIFFs and downloading reconstructions. |
| `predict.py` | Standalone Python script for command-line GeoTIFF inference. |
| `requirements.txt` | Python dependencies required to run the application. |
| `2013_2019_satellite_image_reconstruction_model.keras` | Trained U-Net reconstruction model. |
| `model history.xlsx` | Epoch-by-epoch training and validation performance metrics. |
| `.streamlit/config.toml` | Streamlit server configuration, including the `500 MB` upload limit. |

---

## 4. Live Application

The web application is deployed on **Streamlit Community Cloud**:

**[Launch Nairobi Landsat 8 Cloud Mask Reconstruction App](https://nairobi-landsat-cloud-removal-hly5vpd8o3kcazjqnmb8qm.streamlit.app/)**

Users can upload both GeoTIFF inputs, view image previews, process satellite imagery and download the resulting seven-band GeoTIFF directly through their web browser.

---

## 5. Input Data Requirements

The application requires two georeferenced `.tif` or `.tiff` files.

### Input 1: Cloudy or Cloud-Masked Target Image (`8` Bands)

Upload a Landsat 8 GeoTIFF ordered as follows:

| Band Index | Band Name | Role |
| :---: | :--- | :--- |
| `1` | `BLUE` | Optical surface reflectance |
| `2` | `GREEN` | Optical surface reflectance |
| `3` | `RED` | Optical surface reflectance |
| `4` | `NIR` | Optical surface reflectance |
| `5` | `SWIR1` | Optical surface reflectance |
| `6` | `SWIR2` | Optical surface reflectance |
| `7` | `QA_PIXEL` | Cloud and cloud-shadow quality bitmask |
| `8` | `TEMPERATURE` | Land surface temperature (Kelvin) |

### Input 2: Clean Seasonal Median Reference (`7` or `8` Bands)

Upload a cloud-free seasonal median reference GeoTIFF from the same climatological season as the target observation (e.g., a target scene from the March – May long rains season and a reference scene from the same season, e.g., a dry-season target scene and a reference scene from the dry season, January – February or June – September).

The application accepts two band layouts for the seasonal median reference:

- **8-band GeoTIFF:** `BLUE, GREEN, RED, NIR, SWIR1, SWIR2, QA_PIXEL, TEMPERATURE`
  Supported for compatibility when exporting both the target and reference images using the same 8-band preprocessing pipeline. During preprocessing, the application automatically skips Band 7 (`QA_PIXEL` at array index `6`) and extracts only the seven physical bands (`BLUE` through `SWIR2` plus `TEMPERATURE` at array index `7`).
- **7-band GeoTIFF (Recommended):** `BLUE, GREEN, RED, NIR, SWIR1, SWIR2, TEMPERATURE`
Contains only the six optical surface reflectance bands and the Kelvin land surface temperature band. This is the preferred format for multi-image `.median()` composites because pixel-wise median aggregation produces valid physical values across all seven layers without generating meaningless quality-bitmask averages.


### Spatial Compatibility Requirements

Both uploaded GeoTIFFs must share matching:

- **Raster dimensions:** `width` and `height`.
- **Coordinate Reference System:** `CRS`.
- **Affine transformation:** Pixel grid alignment and resolution.

> [!IMPORTANT]
> The application validates matching dimensions, CRS, and affine transforms. It does **not** automatically reproject, resample, or align images with different spatial grids. Ensure both inputs are prepared on the same pixel grid before uploading.

---

## 6. Image Reconstruction Workflow

1. **Image Upload:** Upload your cloudy or cloud-masked Landsat 8 GeoTIFF and your clean seasonal median GeoTIFF.
2. **Input Validation:** Check that both files have the required band counts, matching image dimensions (`width` and `height`), and identical spatial grids (`CRS` and `transform`).
3. **Band Preparation and Scaling:** Extract the six optical bands (`BLUE` to `SWIR2`) and one thermal band (`TEMPERATURE`). Normalize the optical and thermal values using their respective preprocessing ranges.
4. **Cloud and Gap Detection:** Use `QA_PIXEL` (bit 3 for clouds and bit 4 for cloud shadows) and zero-value detection to identify cloud- and shadow-affected pixels and previously masked gaps.
5. **Validity Mask Generation:** Create a binary mask identifying valid clear-sky pixels (`1`) and pixels requiring reconstruction (`0`), including detected image borders.
6. **Patch Extraction:** Prepare the image boundaries and divide the imagery into `256 × 256` pixel patches.
7. **AI Prediction:** Feed each patch, together with its validity mask and corresponding seasonal reference data, into the Multi-Temporal U-Net to predict missing surface information.
8. **Image Blending:** Retain valid clear-sky observations and use model predictions to reconstruct pixels identified as missing or cloud-affected.
9. **Inverse Scaling:** Convert normalized predictions back into physical surface reflectance values and Kelvin temperatures.
10. **GeoTIFF Export:** Save the reconstructed image as a georeferenced seven-band `Float32` GeoTIFF, retaining the target image's spatial metadata for use in QGIS or ArcGIS.
---

## 7. Reconstruction and Blending

Instead of replacing the entire scene with model-generated predictions, the pipeline blends available observations with model reconstructions.

- **Clear-Sky Pixels:** Retained from the original target observation through clear-mask blending.
- **Cloud and Shadow Holes:** Filled using Multi-Temporal U-Net predictions.
- **Output Bands:** Predictions are inverse-scaled to physical units (surface reflectance for `BLUE, GREEN, RED, NIR, SWIR1, SWIR2`, and Kelvin for `TEMPERATURE`).

> [!NOTE]
> Optical and thermal values are clipped to the model's configured preprocessing ranges during normalisation. Surface reflectance values are clipped to `[-0.05, 1.2]`, while thermal values are clipped to the equivalent of `273.15 K` to `328.15 K`. Consequently, original values outside these ranges cannot be recovered exactly during inverse scaling.

---

## 8. Installation and Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/romanajacky/nairobi-landsat-cloud-removal.git
cd nairobi-landsat-cloud-removal
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the Streamlit application locally

```bash
streamlit run streamlit_app.py
```

The application will open in your default browser.

<details>
<summary><strong>View requirements.txt Dependencies</strong></summary>

```text
tensorflow>=2.16.0
numpy>=1.26.0
rasterio>=1.3.9
scipy>=1.11.0
pandas>=2.1.0
openpyxl>=3.1.2
streamlit>=1.49.0
```

</details>

---

## 9. Streamlit Configuration

Server upload limits are configured in `.streamlit/config.toml` to accommodate larger multi-band satellite GeoTIFFs.

```toml
[server]
maxUploadSize = 500
```

This sets the maximum permitted upload size to `500 MB`. Streamlit's default XSRF protection is retained.

---

## 10. Google Earth Engine Data Preparation

Google Earth Engine (GEE) can be used to prepare calibrated Landsat 8 scenes and seasonal median reference composites over Nairobi County.

The workflow involves:

1. Define **Nairobi County** as the Area of Interest using `FAO/GAUL/2015/level1`.
2. Filter `LANDSAT/LC08/C02/T1_L2` by the required date range and season.
3. Apply `QA_PIXEL` cloud and cloud-shadow masking using bits 3 and 4.
4. Apply Collection 2 Level-2 physical scale factors:
   - Optical bands: `0.0000275 × DN - 0.2`
   - Thermal band: `0.00341802 × DN + 149.0`
5. Select the six optical bands and temperature band.
6. Generate the seasonal median composite.
7. Clip the composite to Nairobi County.
8. Export the target and reference images using the exact same CRS and pixel grid.

### Example: Landsat 8 MAM 2013 Seasonal Median Composite

The following example generates a March–May 2013 Landsat 8 seasonal median composite. This is a single-season example and is distinct from the model's broader 2013–2019 training period.

<details>
<summary><strong>Click to Expand GEE Script: Landsat 8 MAM 2013 Seasonal Median Composite</strong></summary>

```javascript
// --------------------------------------------------
// 2013 MAM LANDSAT 8 SEASONAL MEDIAN COMPOSITE
// --------------------------------------------------

var L8_2013_MAM = L8.filterDate(
  '2013-03-01',
  '2013-06-01'
);

print(
  'Number of Landsat 8 images in 2013 MAM:',
  L8_2013_MAM.size()
);

// Calculate seasonal median across 7 physical bands
var median_2013_MAM = L8_2013_MAM
  .select([
    'BLUE',
    'GREEN',
    'RED',
    'NIR',
    'SWIR1',
    'SWIR2',
    'TEMPERATURE'
  ])
  .median()
  .clip(nairobi);

// Display preview on map
Map.centerObject(nairobi, 10);

Map.addLayer(
  median_2013_MAM,
  {
    bands: ['RED', 'GREEN', 'BLUE'],
    min: 0,
    max: 0.3,
    gamma: 1.1
  },
  'Nairobi 2013 MAM Landsat 8 Median'
);

// Export 7-band GeoTIFF
Export.image.toDrive({
  image: median_2013_MAM.toFloat(),
  description: 'Nairobi_Landsat8_Median_2013_MAM',
  folder: 'GEE_Exports',
  fileNamePrefix: 'Nairobi_Landsat8_Median_2013_MAM',
  region: nairobi.geometry(),
  scale: 30,
  crs: 'EPSG:4326',
  maxPixels: 1e13,
  fileFormat: 'GeoTIFF'
});
```

</details>

> [!WARNING]
> Do not include `QA_PIXEL` when computing a multi-image `.median()`, as median bitmask integers do not represent valid pixel quality flags.
>
> The example uses `EPSG:4326` as its export CRS. This is not automatically compatible with every target GeoTIFF. Before uploading, prepare the reference image to match the target's actual CRS, dimensions, and affine transform.

---

## 11. Output

The application exports a georeferenced **seven-band `Float32` GeoTIFF** suitable for further analysis in **QGIS**, **ArcGIS**, or Python geospatial workflows.

| Band | Name | Physical Unit / Description |
| :---: | :--- | :--- |
| `1` | `BLUE` | Surface reflectance (Blue) |
| `2` | `GREEN` | Surface reflectance (Green) |
| `3` | `RED` | Surface reflectance (Red) |
| `4` | `NIR` | Surface reflectance (Near-Infrared) |
| `5` | `SWIR1` | Surface reflectance (Shortwave Infrared 1) |
| `6` | `SWIR2` | Surface reflectance (Shortwave Infrared 2) |
| `7` | `TEMPERATURE` | Land surface temperature (Kelvin) |

---

## 12. Technologies Used

- **Google Earth Engine and Landsat 8 Collection 2 Level-2:** Satellite imagery filtering, cloud masking, and seasonal compositing.
- **Python and TensorFlow / Keras:** Multi-Temporal U-Net model development and inference.
- **Rasterio:** GeoTIFF reading, writing, and geospatial metadata handling.
- **NumPy and SciPy:** Numerical operations and array processing.
- **Streamlit:** Interactive web application and cloud deployment.

---

## 13. Limitations

- **Geographic Specificity:** The model was trained using imagery over Nairobi County, Kenya. Generalization to other geographical areas and environmental conditions may vary.
- **Reference Dependency:** Reconstruction quality depends on the availability and quality of a clean seasonal median reference composite.
- **Grid Alignment:** Target and reference GeoTIFFs must have matching raster dimensions, CRS, and affine transforms.
- **No Automatic Reprojection:** The application validates spatial compatibility but does not automatically reproject or resample incompatible inputs.
- **Analytical Scope:** Reconstructed values represent model predictions and should be validated before use in high-precision quantitative applications or transient event detection.
- **Band Output:** The application reconstructs seven physical bands and does not reconstruct `QA_PIXEL`.

---

## 14. Citation

If you use this model, application, or codebase in research or geospatial workflows, please cite:

```bibtex
@misc{romana2026nairobi_cloud_removal,
  author       = {Romana, Jacky},
  title        = {Multi-Temporal U-Net for Landsat 8 Cloud Mask Reconstruction (Nairobi, Kenya)},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/romanajacky/nairobi-landsat-cloud-removal}}
}
```

---

## 15. License

This project is licensed under the **MIT License** — see the [`LICENSE`](LICENSE) file for details.
